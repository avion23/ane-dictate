"""Repeatable, mechanically gated Cohere Transcribe 2.0 weight-fixing & export pipeline (`ane-weights cohere-pipeline`).

Drives an explicit, introspectable FSM from an immutable `model.stock.safetensors` checkpoint through:
  1. Clean stock verification (`inspect_cohere_checkpoint`)
  2. Control-token vitality (norm floor + unused `<|spltoken*|>` centroid cosine) and data-driven 3-tier
     `FP16`/`Q8`/`W4_LUT` outlier/kurtosis/rank-1 protection planning (`build_encoder_q4_protection_plan`)
  3. Staged CoreML ANE export enforcing exact `cpu_head_v2`/`v3`/`v3_hybrid` allowlist, 100% ANE placement
     (`cpu_ops == 0`), and hard iOS Jetsam byte ceilings (`<= 1,280 MiB` for `q4`, `<= 2,400 MiB` for `q8`)
  4. Optional paired quality (`eval quality` + `eval compare --gate`) and daemon latency (`bench/latency.py --baseline`)
     non-inferiority gates
  5. Atomic promotion to `--out` ONLY when every requested gate passes (existing bundle stays untouched on failure).
"""

from __future__ import annotations

import argparse
import ctypes
import ctypes.util
import errno
import json
import math
import os
import shutil
import signal
import subprocess
import sys
import tempfile
import time
import uuid
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from enum import StrEnum
from pathlib import Path
from types import ModuleType
from typing import Any

from ane_weights.cohere.audit import (  # noqa: F401
    RssStageTracker,
    StreamingSafetensorsF32,
    audit_bundle_manifest,
    audit_cohere_cpu_head_v2,
    audit_cohere_mlmodelc_stage,
    augment_multi_output_mil_statements,
    config_from_cohere_vocab,
    current_rss_high_water_bytes,
    discover_cohere_bundle_stages,
    validate_cohere_vocab,
    verify_cohere_bundle,
)
from ane_weights.cohere.baseline import inspect_cohere_checkpoint
from ane_weights.cohere.hf_bundle import (
    is_safe_manifest_rel_path,
    load_strict_json_object,
    verify_cohere_bundle_manifest,
)
from ane_weights.cohere.spec import (
    CohereConfig,
    DecoderQ4Policy,
    PrecisionTier,
    build_encoder_q4_protection_plan,
    cohere_ane_residual_scale,
    estimate_bundle_footprint_bytes,
    plan_runtime_ane_stages,
    resolve_control_vocab,
    resolve_decoder_q4_policy,
    validate_control_token_vitality,
)
from ane_weights.eval import compare as eval_compare
from ane_weights.safetensors_io import (
    STOCK_SAFETENSORS_NAME,
    load_fp8_scales_safetensors,
    resolve_stock_safetensors_path,
    sha256_file,
)
from ane_weights.weight_guard_cli import run_canonical_weight_guard_gate

_STANDALONE_MAX_WER_PCT = 15.0
_DEFAULT_EVAL_TIMEOUT_S = 1800.0
_DEFAULT_BENCH_TIMEOUT_S = 600.0
_ORIG_SUBPROCESS_RUN = subprocess.run
_DARWIN_AT_FDCWD = -2
_DARWIN_RENAME_SWAP = 0x00000002
_DARWIN_RENAME_EXCL = 0x00000004
CLI_DESCRIPTION = (
    "Repeatable gated Cohere 2.0 audit, 3-tier ANE CoreML export, Jetsam & quality/latency promotion"
)


@dataclass(frozen=True, slots=True)
class GateEvidence:
    """Immutable evidence record authorizing (or refusing) release publication."""

    quality: bool | None
    latency: bool | None
    bundle_sha256: str
    evidence_dir: Path


def release_allowed(evidence: GateEvidence) -> bool:
    """Returns True iff both quality and latency gates explicitly passed (never None/skipped/False)."""
    return evidence.quality is True and evidence.latency is True


def _enforce_shipping_encoder_tiers(bundle_verify: Mapping[str, Any]) -> None:
    """Rejects sub-4-bit encoder LUT tiers (W1_LUT/W2_LUT) from shipping `cohere-pipeline` bundles."""
    mac_law = bundle_verify.get("mac_law")
    tc = mac_law.get("tier_counts") if isinstance(mac_law, Mapping) else None
    if not isinstance(tc, Mapping):
        return
    n_w1 = int(tc.get("w1_lut", 0))
    n_w2 = int(tc.get("w2_lut", 0))
    if n_w1 > 0 or n_w2 > 0:
        raise ValueError(
            f"Shipping cohere-pipeline forbids sub-4-bit encoder LUT tiers "
            f"(found W1_LUT={n_w1}, W2_LUT={n_w2}); use W4_LUT GPTQ"
        )


def _elapsed_seconds(t_start_ns: int) -> float:
    return round((time.monotonic_ns() - t_start_ns) / 1e9, 3)


def _validate_timeout(timeout_s: float, *, name: str) -> float:
    if isinstance(timeout_s, bool) or not math.isfinite(timeout_s) or timeout_s <= 0.0:
        raise ValueError(f"{name} must be finite and > 0, got {timeout_s!r}")
    return float(timeout_s)


def _terminate_process_group(proc: subprocess.Popen[str]) -> None:
    try:
        os.killpg(proc.pid, signal.SIGTERM)
    except ProcessLookupError:
        pass
    try:
        proc.communicate(timeout=2.0)
    except subprocess.TimeoutExpired:
        try:
            os.killpg(proc.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        proc.communicate()


def _run_subprocess_with_timeout(
    cmd: Sequence[str],
    *,
    timeout_s: float,
) -> subprocess.CompletedProcess[str]:
    """Runs a subprocess with explicit timeout and process-group cleanup on timeout."""
    timeout_val = _validate_timeout(timeout_s, name="timeout_s")
    cmd_list = list(cmd)
    if subprocess.run is not _ORIG_SUBPROCESS_RUN:
        return subprocess.run(
            cmd_list,
            capture_output=True,
            text=True,
            check=False,
            timeout=timeout_val,
        )
    proc = subprocess.Popen(
        cmd_list,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        start_new_session=True,
    )
    try:
        stdout, stderr = proc.communicate(timeout=timeout_val)
    except subprocess.TimeoutExpired:
        _terminate_process_group(proc)
        raise
    return subprocess.CompletedProcess(cmd_list, proc.returncode, stdout=stdout, stderr=stderr)


class CoherePipelineState(StrEnum):
    """Explicit lifecycle states of `ane-weights cohere-pipeline`."""

    IDLE = "idle"
    STOCK_VERIFIED = "stock_verified"
    AUDITED = "audited"
    EXPORTED = "exported"
    GATED_PASS = "gated_pass"
    LOCAL_UNVERIFIED = "local_unverified"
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
    PROMOTE_LOCAL_UNVERIFIED = "promote_local_unverified"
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
            return CoherePipelineState.LOCAL_UNVERIFIED, CoherePipelineEffect.PROMOTE_LOCAL_UNVERIFIED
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
            | CoherePipelineState.LOCAL_UNVERIFIED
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


class CoherePipelineSubcommand(StrEnum):
    """Optional subcommands under `ane-weights cohere-pipeline`."""

    VERIFY = "verify"



def load_exporter_module() -> ModuleType:
    from ane_weights.cohere import exporter

    return exporter


def _parse_tokenizer_control_ids(model_dir: Path, cfg: CohereConfig) -> tuple[list[str], dict[str, int]]:
    tok_raw = json.loads((model_dir / "tokenizer.json").read_text(encoding="utf-8"))
    pieces, control_ids, _ = resolve_control_vocab(tok_raw, cfg.dec_vocab)
    return pieces, control_ids


def record_file_in_bundle_manifest(bundle_dir: Path, file_path: Path) -> None:
    """Atomically updates `bundle_manifest.json` after writing post-export reports inside `bundle_dir`."""
    manifest_path = bundle_dir / "bundle_manifest.json"
    if manifest_path.is_symlink() or not manifest_path.is_file():
        raise FileNotFoundError(f"missing or invalid bundle_manifest.json in {bundle_dir}")
    manifest = load_strict_json_object(manifest_path)
    files = manifest.get("files")
    if not isinstance(files, dict):
        raise ValueError(f"{manifest_path}: missing or malformed 'files' mapping")
    if file_path.is_symlink() or not file_path.is_file():
        raise FileNotFoundError(f"cannot record missing or symlink file in manifest: {file_path}")
    rel = file_path.relative_to(bundle_dir).as_posix()
    if not is_safe_manifest_rel_path(rel):
        raise ValueError(f"unsafe relative path for manifest entry: {rel!r}")
    size = file_path.stat().st_size
    if size <= 0:
        raise ValueError(f"cannot record empty file in manifest: {rel}")
    digest = sha256_file(file_path)
    files[rel] = {"bytes": int(size), "sha256": digest}
    manifest["files"] = dict(sorted(files.items()))
    payload = json.dumps(manifest, indent=2) + "\n"
    tmp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=manifest_path.parent,
            prefix=f".{manifest_path.name}.",
            suffix=".tmp",
            delete=False,
        ) as handle:
            tmp_path = Path(handle.name)
            handle.write(payload)
            handle.flush()
            os.fsync(handle.fileno())
        os.chmod(tmp_path, 0o644)
        os.replace(tmp_path, manifest_path)
    except BaseException:
        if tmp_path is not None and tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
        raise


def _darwin_renameatx_np(src: Path, dst: Path, flags: int) -> None:
    """Calls macOS `renameatx_np(AT_FDCWD, src, AT_FDCWD, dst, flags)` via libc."""
    if sys.platform != "darwin":
        raise NotImplementedError("atomic directory swap requires macOS renameatx_np(RENAME_SWAP)")
    libc_name = ctypes.util.find_library("c") or "libc.dylib"
    libc = ctypes.CDLL(libc_name, use_errno=True)
    fn = getattr(libc, "renameatx_np", None)
    if fn is None:
        raise NotImplementedError("libc does not expose renameatx_np on this platform")
    fn.argtypes = [ctypes.c_int, ctypes.c_char_p, ctypes.c_int, ctypes.c_char_p, ctypes.c_uint]
    fn.restype = ctypes.c_int
    ctypes.set_errno(0)
    rc = fn(_DARWIN_AT_FDCWD, os.fsencode(src), _DARWIN_AT_FDCWD, os.fsencode(dst), flags)
    if rc != 0:
        err = ctypes.get_errno()
        raise OSError(err, os.strerror(err), str(src), str(dst))


def _fsync_dir(directory: Path) -> None:
    fd = os.open(str(directory), os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def _atomic_promote_dir(staging_bundle: Path, target_bundle: Path) -> dict[str, Any]:
    """Atomically publishes `staging_bundle` at `target_bundle` on the same volume.

    Uses macOS `renameatx_np(..., RENAME_SWAP)` when `target_bundle` already exists, and
    atomic exclusive rename (`RENAME_EXCL`) when `target_bundle` does not yet exist.
    Post-commit cleanup failure of the swapped-out old bundle is reported in `cleanup_error`
    and never raises as a publication failure.
    """
    if not staging_bundle.is_dir():
        raise FileNotFoundError(f"staged bundle directory does not exist: {staging_bundle}")
    target_bundle.parent.mkdir(parents=True, exist_ok=True)
    src_dev = os.lstat(staging_bundle).st_dev
    dst_parent_dev = os.lstat(target_bundle.parent).st_dev
    if src_dev != dst_parent_dev:
        raise OSError(
            errno.EXDEV,
            "Cross-volume atomic bundle promotion is unsupported; stage on the destination volume",
            str(staging_bundle),
            str(target_bundle),
        )

    target_exists = target_bundle.exists() or target_bundle.is_symlink()
    if target_exists:
        if os.lstat(target_bundle).st_dev != src_dev:
            raise OSError(
                errno.EXDEV,
                "Cross-volume atomic bundle swap is unsupported",
                str(staging_bundle),
                str(target_bundle),
            )
        _darwin_renameatx_np(staging_bundle, target_bundle, _DARWIN_RENAME_SWAP)
        method = "renameatx_np_swap"
    else:
        if sys.platform == "darwin":
            _darwin_renameatx_np(staging_bundle, target_bundle, _DARWIN_RENAME_EXCL)
            method = "renameatx_np_excl"
        else:
            os.rename(staging_bundle, target_bundle)
            method = "rename"

    # Publication is now committed at `target_bundle`. Any subsequent error is strictly post-commit GC/durability.
    cleanup_error: str | None = None
    try:
        _fsync_dir(target_bundle.parent)
    except OSError as exc:
        cleanup_error = f"fsync_dir: {type(exc).__name__}: {exc}"

    if target_exists and staging_bundle.exists():
        try:
            shutil.rmtree(staging_bundle)
        except OSError as exc:
            gc_msg = f"gc_previous: {type(exc).__name__}: {exc}"
            cleanup_error = gc_msg if cleanup_error is None else f"{cleanup_error}; {gc_msg}"

    return {
        "committed": True,
        "method": method,
        "cleanup_error": cleanup_error,
    }


def publish_verified(stage: Path, destination: Path, evidence: GateEvidence) -> dict[str, Any]:
    """Atomically publishes a staged bundle for release iff `release_allowed(evidence)` is True."""
    if not release_allowed(evidence):
        raise PermissionError(
            f"Release publication refused: quality={evidence.quality!r}, latency={evidence.latency!r}"
        )
    return _atomic_promote_dir(stage, destination)


def _is_finite_number(val: object) -> bool:
    return not isinstance(val, bool) and isinstance(val, (int, float)) and math.isfinite(float(val))


def _evaluate_standalone_quality_gate(
    cfg_entry: Mapping[str, Any],
    *,
    eval_mode: str,
    max_norm_wer_pct: float = _STANDALONE_MAX_WER_PCT,
    max_open_asr_wer_pct: float = _STANDALONE_MAX_WER_PCT,
) -> dict[str, Any]:
    """Fail-closed standalone quality invariants when `--eval-stream` runs without `--baseline-quality-json`."""
    failures: list[str] = []
    items = cfg_entry.get("items")
    if not isinstance(items, list) or not items:
        failures.append("scored items list is empty")
        items = []

    raw_ns = cfg_entry.get("nonspeech_hallucinated_words")
    if raw_ns is None:
        ns_words = sum(
            int(r.get("hyp_words", 0))
            for r in items
            if isinstance(r, Mapping) and int(r.get("ref_words", 0)) == 0 and int(r.get("norm_ref_words", 0)) == 0
        )
    elif isinstance(raw_ns, bool) or not isinstance(raw_ns, int):
        failures.append(f"invalid nonspeech_hallucinated_words={raw_ns!r}")
        ns_words = -1
    else:
        ns_words = raw_ns
    if ns_words != 0:
        failures.append(f"nonspeech_hallucinated_words={ns_words} != 0")

    raw_adj = cfg_entry.get("adjacent_duplicates")
    adj_dups: int | None
    if raw_adj is not None:
        if isinstance(raw_adj, bool) or not isinstance(raw_adj, int):
            failures.append(f"invalid adjacent_duplicates={raw_adj!r}")
            adj_dups = -1
        else:
            adj_dups = raw_adj
    elif items and any(isinstance(r, Mapping) and "adjacent_duplicates" in r for r in items):
        adj_dups = sum(int(r.get("adjacent_duplicates", 0)) for r in items if isinstance(r, Mapping))
    else:
        adj_dups = None
    warnings: list[str] = []
    if eval_mode == "live" and adj_dups is not None:
        norm_ref_total = sum(
            int(r.get("norm_ref_words", r.get("ref_words", 0))) for r in items if isinstance(r, Mapping)
        )
        max_allowed_dups = max(2, int(0.005 * norm_ref_total))
        if adj_dups > max_allowed_dups:
            failures.append(f"live adjacent_duplicates={adj_dups} > {max_allowed_dups}")
        elif adj_dups > 0:
            warnings.append(f"live adjacent_duplicates={adj_dups} within tolerance ({max_allowed_dups})")

    norm_wer = cfg_entry.get("normalized_speech_wer_pct")
    if not _is_finite_number(norm_wer) or not (0.0 <= float(norm_wer) <= max_norm_wer_pct):
        failures.append(f"normalized_speech_wer_pct={norm_wer!r} outside [0.0, {max_norm_wer_pct}]")

    open_wer = cfg_entry.get("open_asr_speech_wer_pct")
    if open_wer is None:
        open_wer = cfg_entry.get("open_asr_wer_pct")
    if not _is_finite_number(open_wer) or not (0.0 <= float(open_wer) <= max_open_asr_wer_pct):
        failures.append(f"open_asr_wer_pct={open_wer!r} outside [0.0, {max_open_asr_wer_pct}]")

    severe_wer = cfg_entry.get("severe_noise_norm_wer_pct")
    if severe_wer is not None and (not _is_finite_number(severe_wer) or float(severe_wer) < 0.0):
        failures.append(f"severe_noise_norm_wer_pct={severe_wer!r} is non-finite or negative")

    return {
        "passed": len(failures) == 0,
        "eval_mode": eval_mode,
        "nonspeech_hallucinated_words": ns_words,
        "adjacent_duplicates": adj_dups,
        "normalized_speech_wer_pct": float(norm_wer) if _is_finite_number(norm_wer) else None,
        "open_asr_wer_pct": float(open_wer) if _is_finite_number(open_wer) else None,
        "severe_noise_norm_wer_pct": float(severe_wer) if _is_finite_number(severe_wer) else None,
        "max_norm_wer_pct": max_norm_wer_pct,
        "max_open_asr_wer_pct": max_open_asr_wer_pct,
        "failure_reasons": failures,
        "warnings": warnings,
    }


def run_quality_and_bench_gates(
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
    baseline_quality_config: str | None = None,
    eval_timeout_s: float = _DEFAULT_EVAL_TIMEOUT_S,
    bench_timeout_s: float = _DEFAULT_BENCH_TIMEOUT_S,
) -> tuple[bool, dict[str, Any]]:
    if baseline_quality_json is not None and eval_stream_bin is None:
        raise ValueError("--baseline-quality-json requires --eval-stream")
    if baseline_bench_json is not None and bench_bin is None:
        raise ValueError("--baseline-bench-json requires --bench-bin")
    eval_timeout_val = _validate_timeout(eval_timeout_s, name="eval_timeout_s")
    bench_timeout_val = _validate_timeout(bench_timeout_s, name="bench_timeout_s")
    artifacts_dir.mkdir(parents=True, exist_ok=True)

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
        try:
            proc = _run_subprocess_with_timeout(cmd, timeout_s=eval_timeout_val)
        except subprocess.TimeoutExpired:
            gate_report["quality"] = {
                "passed": False,
                "timed_out": True,
                "timeout_s": eval_timeout_val,
                "report_path": str(cand_q_json) if cand_q_json.is_file() else None,
            }
            return False, gate_report
        if proc.returncode != 0 or not cand_q_json.is_file():
            all_passed = False
            gate_report["quality"] = {
                "passed": False,
                "returncode": proc.returncode,
                "stderr_tail": proc.stderr.splitlines()[-15:],
            }
            return False, gate_report
        try:
            q_payload = load_strict_json_object(cand_q_json)
        except (OSError, json.JSONDecodeError, ValueError) as exc:
            raise ValueError(f"{cand_q_json}: malformed quality report: {exc}") from exc
        cfg_entry = q_payload.get(cfg_spec)
        if not isinstance(cfg_entry, dict) or not isinstance(cfg_entry.get("items"), list):
            raise ValueError(f"{cand_q_json}: missing scored config {cfg_spec!r}")
        q_summary = {k: v for k, v in cfg_entry.items() if k != "items"}
        standalone_gate: dict[str, Any] | None = None
        q_passed = True
        if baseline_quality_json is None:
            standalone_gate = _evaluate_standalone_quality_gate(cfg_entry, eval_mode=eval_mode)
            q_passed = bool(standalone_gate["passed"])
            if not q_passed:
                all_passed = False
        gate_report["quality"] = {
            "passed": q_passed,
            "config": cfg_spec,
            "report_path": str(cand_q_json),
            "summary": q_summary,
            "standalone_gate": standalone_gate,
        }

        if baseline_quality_json is not None:
            base_payload = load_strict_json_object(baseline_quality_json)
            resolved_base_cfg = baseline_quality_config or cfg_spec
            if baseline_quality_config is not None and ":" in baseline_quality_config:
                base_cfg_mode = baseline_quality_config.rsplit(":", 1)[-1]
                if base_cfg_mode in ("batch", "live") and base_cfg_mode != eval_mode:
                    raise ValueError(
                        f"--baseline-config {baseline_quality_config!r} mode {base_cfg_mode!r} "
                        f"!= candidate eval_mode {eval_mode!r}"
                    )
            if isinstance(base_payload.get("items"), list):
                base_mode = base_payload.get("mode")
                if base_mode is not None and str(base_mode) != eval_mode:
                    raise ValueError(
                        f"{baseline_quality_json}: baseline mode {base_mode!r} != candidate eval_mode {eval_mode!r}"
                    )
            _, items_a = eval_compare.extract_scored_items(base_payload, resolved_base_cfg)
            _, items_b = eval_compare.extract_scored_items(q_payload, cfg_spec)
            cmp_res = eval_compare.compare_scored_items(
                items_a,
                items_b,
                label_a=baseline_quality_json.name,
                label_b=f"candidate:{cfg_spec}",
                n_resamples=10000,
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
            "-m",
            "ane_weights.latency",
            "--binary",
            str(bench_bin),
            "--backend",
            "cohere-coreml",
            "--precision",
            precision,
            "--mode",
            "serial",
            "--model",
            str(staging_model_root),
            "--json",
            str(cand_b_json),
        ]
        if baseline_bench_json is not None:
            b_cmd.extend(["--baseline", str(baseline_bench_json), "--max-regression-pct", "8"])
        try:
            b_proc = _run_subprocess_with_timeout(b_cmd, timeout_s=bench_timeout_val)
        except subprocess.TimeoutExpired:
            all_passed = False
            gate_report["bench"] = {
                "passed": False,
                "timed_out": True,
                "timeout_s": bench_timeout_val,
                "report_path": str(cand_b_json) if cand_b_json.is_file() else None,
            }
            return False, gate_report
        b_payload: dict[str, Any] | None = None
        if cand_b_json.is_file():
            try:
                b_payload = load_strict_json_object(cand_b_json)
            except (OSError, json.JSONDecodeError, ValueError) as exc:
                raise ValueError(f"{cand_b_json}: malformed bench report: {exc}") from exc
        clips = b_payload.get("clips") if isinstance(b_payload, dict) else None
        b_has_clips = isinstance(clips, dict) and bool(clips)
        b_valid_metrics = False
        if isinstance(clips, dict) and clips:
            b_valid_metrics = True
            for clip_name, clip_metrics in clips.items():
                if not isinstance(clip_metrics, dict):
                    raise ValueError(f"{cand_b_json}: clip {clip_name!r} metrics must be an object")
                total_ms = clip_metrics.get("total_ms")
                if not _is_finite_number(total_ms) or not (float(total_ms) > 0.0):
                    raise ValueError(f"{cand_b_json}: clip {clip_name!r} has invalid total_ms={total_ms!r}")
                enc_ms = clip_metrics.get("encoder_ms")
                if enc_ms is not None and (not _is_finite_number(enc_ms) or not (float(enc_ms) > 0.0)):
                    raise ValueError(f"{cand_b_json}: clip {clip_name!r} has invalid encoder_ms={enc_ms!r}")
                hits = clip_metrics.get("exact_window_hits")
                if hits is not None:
                    if isinstance(hits, bool) or not isinstance(hits, int) or hits != 0:
                        raise ValueError(
                            f"{cand_b_json}: clip {clip_name!r} violated uncached gate with exact_window_hits={hits!r}"
                        )
        b_ok = b_proc.returncode == 0 and cand_b_json.is_file() and b_has_clips and b_valid_metrics
        gate_report["bench"] = {
            "passed": b_ok,
            "returncode": b_proc.returncode,
            "report_path": str(cand_b_json) if cand_b_json.is_file() else None,
            "stderr_tail": b_proc.stderr.splitlines()[-10:] if not b_ok else [],
            "clips": clips if b_has_clips else None,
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
    multifunction: bool = False,
    decoder_q4: bool = False,
    decoder_q4_policy: DecoderQ4Policy | str | None = None,
    w4_per_tensor_row_scale: bool = False,
    static_rmsnorm: bool = False,
    w3_ops: set[str] | None = None,
    skip_enc_layers: Sequence[int] | None = None,
    dry_run: bool = False,
    allow_derived_source: bool = False,
    allow_missing_fp8_scales: bool = False,
    gptq_w4: bool = False,
    calib_dir: Path | None = None,
    calib_clips: Sequence[Path] | None = None,
    gptq_damp_rel: float = 1e-2,
    gptq_block_cols: int = 64,
    gptq_max_frames_per_clip: int = 112,
    gptq_actorder: bool = True,
    gptq_moment: str = "uncentered",
    gptq_bias_correction: bool = False,
    gptq_compute_rtn_baseline: bool = True,
    gptq_multi_condition: bool = True,
    gptq_oas_shrink: bool = True,
    gptq_jlens: bool = True,
    gptq_split_qkv_fisher: bool = True,
    gptq_wk_obc: bool = False,
    gptq_wk_use_col_weights: bool = False,
    gptq_gptaq_alpha: float = 0.15,
    eval_stream_bin: Path | None = None,
    bench_bin: Path | None = None,
    baseline_quality_json: Path | None = None,
    baseline_bench_json: Path | None = None,
    baseline_quality_config: str | None = None,
    skip_eval_gates: bool = False,
    lang: str = "en",
    snr_sweep: bool = True,
    eval_mode: str = "batch",
    report_json: Path | None = None,
) -> dict[str, Any]:
    """Runs the repeatable, mechanically gated Cohere Transcribe 2.0 audit -> export -> eval -> promote pipeline."""
    if baseline_quality_json is not None and eval_stream_bin is None:
        raise ValueError("--baseline-quality-json requires --eval-stream")
    if baseline_bench_json is not None and bench_bin is None:
        raise ValueError("--baseline-bench-json requires --bench-bin")
    if gptq_w4:
        if precision != "q4":
            raise ValueError(f"--gptq-w4 requires precision='q4', got {precision!r}")
        if calib_dir is None and not calib_clips:
            raise FileNotFoundError("Calibration corpus required for --gptq-w4 (pass --calib-dir or --calib-clips)")
        if gptq_moment not in ("uncentered", "centered"):
            raise ValueError(f"--gptq-moment must be 'uncentered' or 'centered', got {gptq_moment!r}")
        if gptq_moment == "centered" and not gptq_bias_correction:
            raise ValueError("--gptq-moment centered requires --gptq-bias-correction")
        if isinstance(gptq_damp_rel, bool) or not math.isfinite(gptq_damp_rel) or gptq_damp_rel <= 0.0:
            raise ValueError(f"--gptq-damp-rel must be finite and > 0, got {gptq_damp_rel!r}")
        if isinstance(gptq_block_cols, bool) or gptq_block_cols <= 0:
            raise ValueError(f"--gptq-block-cols must be > 0, got {gptq_block_cols!r}")
        if isinstance(gptq_max_frames_per_clip, bool) or gptq_max_frames_per_clip <= 0:
            raise ValueError(f"--gptq-max-frames-per-clip must be > 0, got {gptq_max_frames_per_clip!r}")
        if (
            isinstance(gptq_gptaq_alpha, bool)
            or not math.isfinite(gptq_gptaq_alpha)
            or not 0.0 <= gptq_gptaq_alpha <= 1.0
        ):
            raise ValueError(f"--gptq-gptaq-alpha must be finite in [0, 1], got {gptq_gptaq_alpha!r}")

    t_start_ns = time.monotonic_ns()
    rss = RssStageTracker(tag="cohere-pipeline", t_start=time.time())
    rss.mark("start")
    fsm = CoherePipelineFSM()
    fsm.dispatch(CoherePipelineEvent.START)
    resolved_out = out_dir or (model_dir / f"coreml_{precision}")
    target = resolved_out.resolve()
    source = model_dir.resolve()
    if source.is_relative_to(target) or resolved_out.is_symlink():
        raise ValueError("Output must not overlap the model root or point through a symlink")
    if report_json is not None:
        dest = report_json.resolve()
        if dest.is_relative_to(target) or dest in (source / STOCK_SAFETENSORS_NAME, source) or (
            dest.is_relative_to(source) and dest.exists()
        ):
            raise ValueError("Report must not overlap the bundle or overwrite model inputs")
    if 112 not in buckets:
        raise ValueError("Runtime promotion requires the T112 bucket")
    if multifunction and len(set(buckets)) < 2:
        raise ValueError("--multifunction requires at least 2 distinct --buckets (e.g. --buckets 32,112)")
    if skip_enc_layers and not dry_run and (skip_eval_gates or eval_stream_bin is None):
        raise ValueError(
            "Cannot run or promote skip_enc_layers without --eval-stream quality gate "
            "(skip_eval_gates=True or bench-only promotion is forbidden for layer-skipped candidates)"
        )
    if not dry_run and eval_stream_bin is None and not skip_eval_gates:
        raise ValueError(
            "Promotion without --eval-stream is blocked by default "
            "(pass --eval-stream <bin> or explicitly opt out with --skip-eval-gates)"
        )
    staging_parent: Path | None = None

    eff_dec_policy = resolve_decoder_q4_policy(decoder_q4=decoder_q4, decoder_q4_policy=decoder_q4_policy)
    report: dict[str, Any] = {
        "schema": "cohere_pipeline_report_v1",
        "created_utc": datetime.now(UTC).isoformat(),
        "model_dir": str(model_dir),
        "target_out_dir": str(resolved_out),
        "precision": precision,
        "buckets": list(buckets),
        "multifunction": bool(multifunction),
        "decoder_q4": eff_dec_policy is not DecoderQ4Policy.NONE,
        "decoder_q4_policy": eff_dec_policy.value,
        "gptq_w4": bool(gptq_w4),
        "dry_run": dry_run,
        "promoted": False,
    }

    try:
        # Step 1: Immutable stock checkpoint gate.
        audit = inspect_cohere_checkpoint(model_dir)
        if not allow_derived_source and (not audit.is_clean_stock or audit.checkpoint.name != STOCK_SAFETENSORS_NAME):
            raise ValueError(
                f"Refusing non-stock source checkpoint {audit.checkpoint} (pass --allow-derived-source to override)"
            )
        stock_audit: dict[str, Any] = {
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
        if not audit.is_clean_stock:
            stock_audit["source_sha256"] = audit.source_sha256
            stock_audit["derived_stage"] = audit.derived_stage
        report["stock_audit"] = stock_audit
        rss.mark("stock_verified")
        fsm.dispatch(CoherePipelineEvent.STOCK_OK)

        # Step 2: Control-token vitality (norm + unused spltoken centroid cosine) + 3-tier outlier/rank-1 audit.
        # Stream per-tensor via `_StreamingSafetensorsF32` (never materialize the full multi-GB checkpoint).
        fp8_file = model_dir / "fp8_scales.safetensors"
        if not fp8_file.is_file() and not allow_missing_fp8_scales:
            raise FileNotFoundError(
                f"fp8_scales.safetensors not found in {model_dir} "
                "(required to enforce the ANE Q8 fp8 < 150 MAC law; pass --allow-missing-fp8-scales to opt out)"
            )
        fp8_scales = load_fp8_scales_safetensors(fp8_file) if fp8_file.is_file() else {}
        pieces, control_ids = _parse_tokenizer_control_ids(model_dir, audit.config)
        with StreamingSafetensorsF32(audit.checkpoint) as weights:
            emb_w = weights["transf_decoder._decoder.embedding.token_embedding.weight"]
            vitality = validate_control_token_vitality(emb_w, control_ids, pieces=pieces)
            del emb_w
            q4_plan = build_encoder_q4_protection_plan(
                audit.config,
                weights,
                fp8_scales,
                precision=precision,
                layer_start=0,
                layer_end=audit.config.enc_layers,
                require_complete_fp8=bool(fp8_scales),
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
        rss.mark("weight_audit")
        if dry_run:
            fsm.dispatch(CoherePipelineEvent.DRY_RUN_DONE)
            report["passed"] = True
            report["release_allowed"] = False
            report["elapsed_s"] = _elapsed_seconds(t_start_ns)
            report["rss_hwm"] = rss.summary()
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
        rss.mark("weights_released")

        # Step 3: Export into isolated staging directory (never mutates target_out_dir before gates pass).
        exporter = load_exporter_module()
        resolved_out.parent.mkdir(parents=True, exist_ok=True)
        staging_parent = Path(tempfile.mkdtemp(prefix=f"cohere_pipe_{os.getpid()}_", dir=str(resolved_out.parent)))
        staging_bundle = staging_parent / f"coreml_{precision}"
        export_kwargs: dict[str, Any] = {
            "precision": precision,
            "buckets": buckets,
            "q4_plan": None if gptq_w4 else q4_plan,
            "stock_sha256": audit.sha256,
            "verify_manifest_sha256": False,
            "emit_weight_receipt": False,
            "run_weight_guard": False,
        }
        if multifunction:
            export_kwargs["multifunction"] = True
        if w4_per_tensor_row_scale:
            export_kwargs["w4_per_tensor_row_scale"] = True
        if static_rmsnorm:
            export_kwargs["static_rmsnorm"] = True
        if w3_ops:
            export_kwargs["w3_ops"] = set(w3_ops)
        if skip_enc_layers:
            export_kwargs["skip_enc_layers"] = [int(i) for i in skip_enc_layers]
        if eff_dec_policy is not DecoderQ4Policy.NONE:
            export_kwargs["decoder_q4_policy"] = eff_dec_policy.value
        if allow_missing_fp8_scales:
            export_kwargs["allow_missing_fp8_scales"] = True
        if gptq_w4:
            export_kwargs.update(
                gptq_w4=True,
                calib_dir=calib_dir,
                calib_clips=tuple(calib_clips) if calib_clips is not None else None,
                gptq_damp_rel=gptq_damp_rel,
                gptq_block_cols=gptq_block_cols,
                gptq_max_frames_per_clip=gptq_max_frames_per_clip,
                gptq_actorder=gptq_actorder,
                gptq_moment_mode=exporter.GptqMomentMode(gptq_moment),
                gptq_bias_correction=gptq_bias_correction,
                gptq_compute_rtn_baseline=gptq_compute_rtn_baseline,
                gptq_multi_condition=gptq_multi_condition,
                gptq_oas_shrink=gptq_oas_shrink,
                gptq_jlens=gptq_jlens,
                gptq_split_qkv_fisher=gptq_split_qkv_fisher,
                gptq_wk_obc=gptq_wk_obc,
                gptq_wk_use_col_weights=gptq_wk_use_col_weights,
                gptq_gptaq_alpha=gptq_gptaq_alpha,
            )
        export_report = exporter.export_cohere_bundle(
            model_dir,
            staging_bundle,
            **export_kwargs,
        )
        if (
            resolve_stock_safetensors_path(model_dir) != audit.checkpoint
            or sha256_file(audit.checkpoint) != audit.sha256
        ):
            raise ValueError("Source checkpoint changed during export")
        report["export"] = export_report
        gptq_meta = export_report.get("gptq_w4")
        if isinstance(gptq_meta, Mapping):
            from ane_weights.interp.checkpoint import sanitize_portable_paths

            report["gptq_w4"] = sanitize_portable_paths(
                {
                    "mean_mse_gptq": gptq_meta.get("mean_mse_gptq"),
                    "mean_mse_rtn": gptq_meta.get("mean_mse_rtn"),
                    "mse_ratio": gptq_meta.get("mse_ratio"),
                    "calib_clip_hashes": gptq_meta.get("calib_clip_hashes"),
                    "calib_languages": gptq_meta.get("calib_languages"),
                    "leakage_audit": gptq_meta.get("leakage_audit"),
                }
            )
        rss.mark("exported")

        # Step 3b: Direct disk audit of staged `.mlmodelc` + `cpu_head_v2` bundle before eval/promotion.
        report["bundle_verify"] = verify_cohere_bundle(
            staging_bundle,
            fp8_scales_path=fp8_file if fp8_file.is_file() else None,
            precision=precision,
            allow_missing_fp8_scales=allow_missing_fp8_scales,
            verify_sha256=True,
        )
        _enforce_shipping_encoder_tiers(report["bundle_verify"])
        report["canonical_weight_guard"] = run_canonical_weight_guard_gate(
            staging_bundle, ane_fp16=True, emit_receipt=False
        )
        rss.mark("bundle_verified")
        fsm.dispatch(CoherePipelineEvent.EXPORT_OK)

        # Step 4: Quality & latency gates (promotion without --eval-stream requires explicit --skip-eval-gates).
        # Durable evidence dir sits adjacent to `--out`, OUTSIDE `staging_parent`, so returned paths stay readable.
        run_id = f"{datetime.now(UTC).strftime('%Y%m%dT%H%M%SZ')}_{os.getpid()}_{uuid.uuid4().hex[:8]}"
        evidence_dir = resolved_out.with_name(f"{resolved_out.name}.evidence") / run_id
        evidence_dir.mkdir(parents=True, exist_ok=True)
        report["evidence_dir"] = str(evidence_dir)

        q_status: bool | None = None
        b_status: bool | None = None
        local_unverified = False
        if eval_stream_bin is None and bench_bin is None:
            if not skip_eval_gates:
                raise ValueError("Cannot skip evaluation gates without skip_eval_gates=True")
            eff = fsm.dispatch(CoherePipelineEvent.EVAL_SKIPPED)
            gates_passed = True
            local_unverified = True
            report["gates"] = {
                "skipped": True,
                "skip_eval_gates": True,
                "release_eligible": False,
                "status": CoherePipelineState.LOCAL_UNVERIFIED.value,
            }
        else:
            gates_passed, gate_report = run_quality_and_bench_gates(
                staging_model_root=staging_parent,
                precision=precision,
                eval_stream_bin=eval_stream_bin,
                bench_bin=bench_bin,
                baseline_quality_json=baseline_quality_json,
                baseline_bench_json=baseline_bench_json,
                lang=lang,
                snr_sweep=snr_sweep,
                eval_mode=eval_mode,
                artifacts_dir=evidence_dir,
                baseline_quality_config=baseline_quality_config,
            )
            if eval_stream_bin is not None:
                q_entry = gate_report.get("quality")
                q_ok = isinstance(q_entry, Mapping) and q_entry.get("passed") is True
                cmp_entry = gate_report.get("compare")
                cmp_ok = (
                    True
                    if cmp_entry is None
                    else (isinstance(cmp_entry, Mapping) and cmp_entry.get("passed") is True)
                )
                q_status = q_ok and cmp_ok
            if bench_bin is not None:
                b_entry = gate_report.get("bench")
                b_status = isinstance(b_entry, Mapping) and b_entry.get("passed") is True
            report["gates"] = gate_report
            rss.mark("gates_done")
            eff = fsm.dispatch(CoherePipelineEvent.GATES_PASSED if gates_passed else CoherePipelineEvent.GATES_FAILED)

        # Step 5: Atomic promotion driven strictly by FSM effect + GateEvidence.
        is_release_eligible = (
            eff is CoherePipelineEffect.PROMOTE_STAGED_BUNDLE
            and q_status is True
            and b_status is True
        )
        should_promote = eff in (
            CoherePipelineEffect.PROMOTE_STAGED_BUNDLE,
            CoherePipelineEffect.PROMOTE_LOCAL_UNVERIFIED,
        )
        report["passed"] = bool(gates_passed)
        report["local_unverified"] = local_unverified
        report["release_allowed"] = is_release_eligible
        report["elapsed_s"] = _elapsed_seconds(t_start_ns)
        report["fsm"] = {
            "state": fsm.snapshot().state.value,
            "transitions": fsm.snapshot().transitions,
            "trace": list(fsm.snapshot().trace),
        }
        if should_promote:
            rss.mark("ready_to_promote")
            report["rss_hwm"] = rss.summary()
            pipe_report_path = staging_bundle / "cohere_pipeline_report.json"
            from ane_weights.interp.checkpoint import sanitize_portable_paths

            portable_report = sanitize_portable_paths({**report, "promoted": True})
            pipe_report_path.write_text(json.dumps(portable_report, indent=2) + "\n", encoding="utf-8")
            record_file_in_bundle_manifest(staging_bundle, pipe_report_path)
            verify_cohere_bundle_manifest(staging_bundle, expected_precision=precision)
            bundle_sha256 = sha256_file(staging_bundle / "bundle_manifest.json")
            evidence = GateEvidence(
                quality=q_status,
                latency=b_status,
                bundle_sha256=bundle_sha256,
                evidence_dir=evidence_dir,
            )
            report["bundle_sha256"] = bundle_sha256
            report["release_allowed"] = release_allowed(evidence)
            if eff is CoherePipelineEffect.PROMOTE_STAGED_BUNDLE and release_allowed(evidence):
                pub_result = publish_verified(staging_bundle, resolved_out, evidence)
            else:
                pub_result = _atomic_promote_dir(staging_bundle, resolved_out)
            report["promoted"] = bool(pub_result["committed"])
            report["publication"] = pub_result
            if pub_result["committed"]:
                report["canonical_weight_guard"] = run_canonical_weight_guard_gate(
                    resolved_out, ane_fp16=True, emit_receipt=True
                )
            if pub_result["cleanup_error"] is not None:
                report["cleanup_error"] = pub_result["cleanup_error"]
        else:
            rss.mark("rolled_back")
            report["rss_hwm"] = rss.summary()
        (evidence_dir / "pipeline_report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        if report_json is not None:
            report_json.parent.mkdir(parents=True, exist_ok=True)
            report_json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        return report
    except Exception as exc:
        fsm.dispatch(CoherePipelineEvent.ERROR)
        rss.mark("failed")
        report["passed"] = False
        report["release_allowed"] = False
        report["error"] = f"{type(exc).__name__}: {exc}"
        report["elapsed_s"] = _elapsed_seconds(t_start_ns)
        report["rss_hwm"] = rss.summary()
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
        default=None,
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
        "--w3-ops-json",
        type=Path,
        default=None,
        help="Optional JSON file listing encoder op names to quantize to 3-bit ANE LUTs (PrecisionTier.W3_LUT).",
    )
    parser.add_argument(
        "--skip-enc-layers",
        default="",
        help="Optional comma-separated encoder layer indices to skip (e.g. '17,19,24,29').",
    )
    parser.add_argument(
        "--multifunction",
        action="store_true",
        help=(
            "Merge multiple --buckets (e.g. '32,112') into shared-weight MultiFunction "
            ".mlmodelc stages (macOS 15+/iOS 18+, 1x disk size)."
        ),
    )
    parser.add_argument(
        "--decoder-q4",
        action="store_true",
        help="Quantize decoder layer projections to block-64 Q4 (Matrix4 v3, -39%% cpu_head), keeping lm_head Q8.",
    )
    parser.add_argument(
        "--decoder-q4-policy",
        choices=("none", "all", "keep_ffn_down_i8"),
        default=None,
        help=(
            "Decoder quantization policy: 'none' (v2 Matrix8), 'all' (v3 Q4_b64 layers + Matrix8 lm_head), or "
            "'keep_ffn_down_i8' (v3_hybrid Q4_b64 layers keeping SwiGLU ffn.down + lm_head in Matrix8 INT8)."
        ),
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
    parser.add_argument(
        "--allow-missing-fp8-scales",
        action="store_true",
        help="Explicitly allow running without fp8_scales.safetensors (skips fp8 MAC law checks).",
    )
    parser.add_argument(
        "--gptq-w4",
        action="store_true",
        help="Opt-in Sigma_X-GPTQ W4 quantization for W4_LUT body ops using activation Hessian calibration.",
    )
    parser.add_argument(
        "--calib-dir",
        type=Path,
        default=None,
        help="Directory or manifest.json of WAV calibration clips (required with --gptq-w4 unless --calib-clips).",
    )
    parser.add_argument(
        "--calib-clips",
        type=Path,
        nargs="+",
        default=None,
        help="Explicit WAV calibration clip path(s) for --gptq-w4.",
    )
    parser.add_argument(
        "--gptq-damp-rel",
        type=float,
        default=1e-2,
        help="Relative diagonal damping for Cholesky Hessian inversion in --gptq-w4.",
    )
    parser.add_argument(
        "--gptq-block-cols",
        type=int,
        default=64,
        help="Column block size for --gptq-w4 Cholesky error compensation.",
    )
    parser.add_argument(
        "--gptq-max-frames-per-clip",
        type=int,
        default=112,
        help="Max encoder frames per calibration chunk in --gptq-w4.",
    )
    parser.add_argument(
        "--no-gptq-actorder",
        action="store_true",
        help="Disable descending-Hessian-diagonal column ordering (actorder) in --gptq-w4.",
    )
    parser.add_argument(
        "--gptq-moment",
        choices=("uncentered", "centered"),
        default="uncentered",
        help="Activation second-moment matrix for --gptq-w4 (default: uncentered).",
    )
    parser.add_argument(
        "--gptq-bias-correction",
        action="store_true",
        help="Apply LS bias correction b_hat = b + (W - W_q) @ mu (required for --gptq-moment centered).",
    )
    parser.add_argument(
        "--gptq-skip-rtn-diag",
        action="store_true",
        help="Skip diagnostic RTN k-means baseline pass during --gptq-w4.",
    )
    parser.add_argument(
        "--no-gptq-multi-condition",
        action="store_true",
        help="Disable multi-condition room/cafe/reverb/low-SNR acoustic augmentation on --gptq-w4 calibration clips.",
    )
    parser.add_argument(
        "--no-gptq-oas-shrink",
        action="store_true",
        help="Disable Centered-OAS covariance shrinkage in --gptq-w4.",
    )
    parser.add_argument(
        "--no-gptq-jlens",
        action="store_true",
        help="Disable J-Lens Fisher row/frame weighting in --gptq-w4.",
    )
    parser.add_argument(
        "--no-gptq-split-qkv",
        action="store_true",
        help="Use unified QKV input moment instead of split Softmax-Fisher (H_Q, H_K, H_V) in --gptq-w4.",
    )
    parser.add_argument(
        "--gptq-wk-obc",
        action="store_true",
        help="Run full OBC Cholesky compensation on K projection in split QKV --gptq-w4.",
    )
    parser.add_argument(
        "--gptq-wk-use-col-weights",
        action="store_true",
        help="Weight K-projection LUT clustering by Hessian diagonal in split QKV --gptq-w4.",
    )
    parser.add_argument(
        "--gptq-gptaq-alpha",
        type=float,
        default=0.15,
        help="Teacher-student GPTAQ residual error cancellation gain in [0, 1] for --gptq-w4.",
    )
    parser.add_argument(
        "--w4-per-tensor-row-scale",
        action="store_true",
        help="Use per-tensor 4-bit LUT + post-conv FP16 relative row RMS scale (g1_row_scale) for faster E5 compile.",
    )
    parser.add_argument(
        "--static-rmsnorm",
        action="store_true",
        help="Hybrid static RMSNorm pre-scale (L0..L5 raw, L6..L47 + final 1/128) for faster E5 compile.",
    )
    parser.add_argument("--eval-stream", type=Path, default=None, help="eval-stream binary for quality gate.")
    parser.add_argument(
        "--skip-eval-gates",
        action="store_true",
        help="Explicitly allow promotion without --eval-stream quality gates (default: fail closed).",
    )
    parser.add_argument("--bench-bin", type=Path, default=None, help="Optional ane-dictate binary for latency gate.")
    parser.add_argument(
        "--baseline-quality-json",
        type=Path,
        default=None,
        help="Baseline eval-quality JSON for paired bootstrap + TOST non-inferiority gate.",
    )
    parser.add_argument(
        "--baseline-config",
        default=None,
        help="Optional baseline config key in --baseline-quality-json (e.g. cohere-coreml:q8:batch).",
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

    sub = parser.add_subparsers(dest="cohere_subcommand", required=False)
    p_ver = sub.add_parser(
        CoherePipelineSubcommand.VERIFY.value,
        help=(
            "Audit an already-exported Cohere .mlmodelc + cpu_head_v2/v3/v3_hybrid bundle directly from disk "
            "(ANE Q8 fp8<150 MAC law, vitality, allowlist, Jetsam budget; no re-export)."
        ),
    )
    p_ver.add_argument("--bundle", type=Path, required=True, help="Exported coreml_<precision> bundle directory.")
    p_ver.add_argument(
        "--fp8-scales",
        type=Path,
        default=None,
        help="Optional explicit fp8_scales.safetensors path (default: <bundle> or <bundle>/..).",
    )
    p_ver.add_argument(
        "--precision",
        choices=("q4", "q8"),
        default=None,
        help="Expected bundle precision (default: manifest or inferred from MIL).",
    )
    p_ver.add_argument(
        "--allow-missing-fp8-scales",
        action="store_true",
        help="Explicitly allow auditing without fp8_scales.safetensors (skips fp8 MAC law checks).",
    )
    p_ver.add_argument(
        "--allow-legacy-ungauged",
        action="store_true",
        help="Explicitly permit auditing legacy bundles built without SwiGLU down / Conformer pw2 input gauges.",
    )
    sha_group = p_ver.add_mutually_exclusive_group()
    sha_group.add_argument(
        "--verify-sha256",
        dest="verify_sha256",
        action="store_true",
        default=True,
        help="Verify full SHA-256 digests for every file listed in bundle_manifest.json (default).",
    )
    sha_group.add_argument(
        "--no-verify-sha256",
        dest="verify_sha256",
        action="store_false",
        help="Skip full SHA-256 digest verification (schema & size checks still run).",
    )
    p_ver.add_argument(
        "--allow-missing-manifest",
        action="store_true",
        help="Explicitly permit auditing a bundle without bundle_manifest.json (requires --no-verify-sha256).",
    )
    p_ver.add_argument("--json", type=Path, default=None, help="Optional output JSON report path.")


def run_cohere_pipeline_args(args: argparse.Namespace) -> int:
    subcmd = getattr(args, "cohere_subcommand", None)
    if subcmd is not None:
        match CoherePipelineSubcommand(subcmd):
            case CoherePipelineSubcommand.VERIFY:
                res = verify_cohere_bundle(
                    args.bundle,
                    fp8_scales_path=args.fp8_scales,
                    precision=args.precision,
                    allow_missing_fp8_scales=bool(args.allow_missing_fp8_scales),
                    allow_legacy_ungauged=bool(getattr(args, "allow_legacy_ungauged", False)),
                    verify_sha256=bool(args.verify_sha256),
                    require_manifest=not bool(getattr(args, "allow_missing_manifest", False)),
                    report_json=args.json,
                )
                _enforce_shipping_encoder_tiers(res)
                ml = res["mac_law"]
                tc = ml["tier_counts"]
                jb = res["jetsam_budget"]
                vit = res["cpu_head"]["vitality"]
                rss_mib = res["rss_hwm"]["peak_rss_mib"]
                print(
                    f"[cohere-pipeline verify] PASS variant={res['model_variant']} precision={res['precision']} "
                    f"buckets={res['buckets']} stages={res['stages_per_bucket']} "
                    f"FP16={tc['fp16']} Q8={tc['q8_channel']} W4={tc['w4_lut']} "
                    f"W4L={tc.get('w4_linear', 0)} W3={tc.get('w3_lut', 0)} "
                    f"max_q8_fp8={ml['max_q8_fp8_scale']} vitality_cos={vit.get('max_unused_centroid_cos')} "
                    f"peak_rss={rss_mib:.1f} MiB elapsed={res['elapsed_s']}s"
                )
                print(
                    f"  jetsam: total={jb['max_single_bucket_bytes'] / (1024 * 1024):.1f} MiB "
                    f"(limit {jb['single_bucket_limit_bytes'] / (1024 * 1024):.0f} MiB), "
                    f"cpu_head={jb['cpu_head_bytes'] / (1024 * 1024):.1f} MiB, "
                    f"max_stage={jb['max_stage_bytes'] / (1024 * 1024):.1f} MiB"
                )
                return 0

    if args.model is None:
        raise ValueError("--model is required (or use `cohere-pipeline verify --bundle <dir>`)")
    buckets = tuple(int(x.strip()) for x in str(args.buckets).split(",") if x.strip())
    if not buckets:
        raise ValueError("--buckets must contain at least one positive integer")
    w3_ops_arg: set[str] | None = None
    w3_path = getattr(args, "w3_ops_json", None)
    if w3_path is not None:
        raw_w3 = json.loads(Path(w3_path).read_text(encoding="utf-8"))
        w3_list = raw_w3["w3_ops"] if isinstance(raw_w3, dict) else raw_w3
        w3_ops_arg = {str(x) for x in w3_list}
    skip_raw = str(getattr(args, "skip_enc_layers", "") or "")
    skip_layers_arg = [int(x.strip()) for x in skip_raw.split(",") if x.strip()]
    res = run_cohere_pipeline(
        args.model,
        args.out,
        precision=args.precision,
        buckets=buckets,
        multifunction=bool(getattr(args, "multifunction", False)),
        decoder_q4=bool(getattr(args, "decoder_q4", False)),
        decoder_q4_policy=getattr(args, "decoder_q4_policy", None),
        w4_per_tensor_row_scale=bool(getattr(args, "w4_per_tensor_row_scale", False)),
        static_rmsnorm=bool(getattr(args, "static_rmsnorm", False)),
        w3_ops=w3_ops_arg,
        skip_enc_layers=skip_layers_arg or None,
        dry_run=bool(args.dry_run),
        allow_derived_source=bool(args.allow_derived_source),
        allow_missing_fp8_scales=bool(args.allow_missing_fp8_scales),
        gptq_w4=bool(getattr(args, "gptq_w4", False)),
        calib_dir=getattr(args, "calib_dir", None),
        calib_clips=tuple(args.calib_clips) if getattr(args, "calib_clips", None) else None,
        gptq_damp_rel=float(getattr(args, "gptq_damp_rel", 1e-2)),
        gptq_block_cols=int(getattr(args, "gptq_block_cols", 64)),
        gptq_max_frames_per_clip=int(getattr(args, "gptq_max_frames_per_clip", 112)),
        gptq_actorder=not bool(getattr(args, "no_gptq_actorder", False)),
        gptq_moment=str(getattr(args, "gptq_moment", "uncentered")),
        gptq_bias_correction=bool(getattr(args, "gptq_bias_correction", False)),
        gptq_compute_rtn_baseline=not bool(getattr(args, "gptq_skip_rtn_diag", False)),
        gptq_multi_condition=not bool(getattr(args, "no_gptq_multi_condition", False)),
        gptq_oas_shrink=not bool(getattr(args, "no_gptq_oas_shrink", False)),
        gptq_jlens=not bool(getattr(args, "no_gptq_jlens", False)),
        gptq_split_qkv_fisher=not bool(getattr(args, "no_gptq_split_qkv", False)),
        gptq_wk_obc=bool(getattr(args, "gptq_wk_obc", False)),
        gptq_wk_use_col_weights=bool(getattr(args, "gptq_wk_use_col_weights", False)),
        gptq_gptaq_alpha=float(getattr(args, "gptq_gptaq_alpha", 0.15)),
        eval_stream_bin=args.eval_stream,
        bench_bin=args.bench_bin,
        baseline_quality_json=args.baseline_quality_json,
        baseline_bench_json=args.baseline_bench_json,
        baseline_quality_config=args.baseline_config,
        skip_eval_gates=bool(getattr(args, "skip_eval_gates", False)),
        lang=str(args.lang),
        snr_sweep=not bool(args.no_snr_sweep),
        eval_mode=str(args.eval_mode),
        report_json=args.json,
    )
    wa = res["weight_audit"]
    vit = wa["vitality"]
    rss_mib = res["rss_hwm"]["peak_rss_mib"]
    status = "PASS" if res["passed"] else "FAIL"
    print(
        f"[cohere-pipeline] {status} state={res['fsm']['state']} promoted={res['promoted']} "
        f"FP16={wa['protected_fp16_count']} Q8={wa['protected_q8_count']} "
        f"vitality_cos={vit.get('max_unused_centroid_cos')} peak_rss={rss_mib:.1f} MiB elapsed={res['elapsed_s']}s"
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
