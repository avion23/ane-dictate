"""Hugging Face release manifest (`bundle_manifest.json`) and Apache-2.0 model card generator for Cohere ANE bundles."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import tempfile
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from ane_weights.cohere.baseline import COHERE_2B_REPO
from ane_weights.cohere.spec import COHERE_SUPPORTED_LANGUAGES
from ane_weights.safetensors_io import (
    DERIVED_META_KEY,
    SOURCE_SHA_META_KEY,
    STAGE_META_KEY,
    read_safetensors_header,
    sha256_file,
)

COHERE_ANE_HF_REPO = "avion23/cohere-transcribe-2.0-ane"
BUNDLE_MANIFEST_SCHEMA_VERSION = 1

def _parse_uint(s: str) -> int | None:
    return int(s) if (s and s.isascii() and s.isdigit()) else None


def _parse_staged_encoder_name(name: str) -> tuple[int, int] | None:
    if not (name.startswith("encoder_s") and name.endswith(".mlmodelc")):
        return None
    body = name[len("encoder_s") : -len(".mlmodelc")]
    s_str, sep, t_str = body.partition("_t")
    if not sep:
        return None
    s_idx, cap = _parse_uint(s_str), _parse_uint(t_str)
    return (s_idx, cap) if (s_idx is not None and cap is not None) else None


def _parse_single_encoder_name(name: str) -> int | None:
    if not (name.startswith("encoder_t") and name.endswith(".mlmodelc")):
        return None
    return _parse_uint(name[len("encoder_t") : -len(".mlmodelc")])


def _parse_multifunc_staged_name(name: str) -> int | None:
    if not (name.startswith("encoder_s") and name.endswith(".mlmodelc")):
        return None
    return _parse_uint(name[len("encoder_s") : -len(".mlmodelc")])


def _parse_bucket_fn_name(name: str) -> int | None:
    return _parse_uint(name[1:]) if name.startswith("t") else None


def _is_sha256_hex(digest: str) -> bool:
    return len(digest) == 64 and all(("0" <= ch <= "9") or ("a" <= ch <= "f") for ch in digest)
_IGNORED_BUNDLE_FILES = frozenset({"bundle_manifest.json", ".DS_Store"})


def is_safe_manifest_rel_path(rel_path: str) -> bool:
    """Returns True iff `rel_path` matches C++ `is_safe_manifest_rel_path` (safe POSIX bundle-relative file path)."""
    if not rel_path or rel_path == "bundle_manifest.json":
        return False
    if rel_path.startswith("/") or rel_path.endswith("/"):
        return False
    if "\\" in rel_path:
        return False
    for ch in rel_path:
        code = ord(ch)
        if code < 0x20 or code == 0x7F:
            return False
    for seg in rel_path.split("/"):
        if not seg or seg in {".", ".."}:
            return False
    return True


def is_valid_sha256_hex(digest: str) -> bool:
    """Returns True iff `digest` is 64 lowercase hexadecimal characters."""
    return _is_sha256_hex(digest)


def _reject_duplicate_json_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    obj: dict[str, Any] = {}
    for key, value in pairs:
        if key in obj:
            raise ValueError(f"duplicate JSON key in manifest: {key!r}")
        obj[key] = value
    return obj


def load_strict_json_object(path: Path) -> dict[str, Any]:
    """Parses a JSON object file while rejecting duplicate keys at every nesting level."""
    raw = json.loads(path.read_text(encoding="utf-8"), object_pairs_hook=_reject_duplicate_json_keys)
    if not isinstance(raw, dict):
        raise ValueError(f"{path}: expected a JSON object, got {type(raw).__name__}")
    return raw


def find_untracked_bundle_files(bundle_dir: Path, tracked_files: Mapping[str, Any]) -> list[str]:
    """Walks `bundle_dir` without following symlinks, rejecting any symlink and returning untracked file paths."""
    root = Path(bundle_dir)
    on_disk: set[str] = set()
    for dirpath, dirnames, filenames in os.walk(root, followlinks=False):
        dirnames.sort()
        filenames.sort()
        cur_dir = Path(dirpath)
        for dname in dirnames:
            dpath = cur_dir / dname
            if dpath.is_symlink():
                raise ValueError(f"symlink directory not permitted in bundle: {dpath.relative_to(root).as_posix()}")
        for fname in filenames:
            fpath = cur_dir / fname
            rel = fpath.relative_to(root).as_posix()
            if fpath.is_symlink():
                raise ValueError(f"symlink file not permitted in bundle: {rel}")
            if fname in _IGNORED_BUNDLE_FILES:
                continue
            on_disk.add(rel)
    return sorted(on_disk - set(tracked_files))


def _infer_precision(bundle_dir: Path, precision: str | None) -> str:
    evidence = set()
    if precision is not None:
        evidence.add(precision)
    if bundle_dir.name in ("coreml_q8", "coreml_q4"):
        evidence.add(bundle_dir.name.removeprefix("coreml_"))
    plan_path = bundle_dir / "plan_report.json"
    if plan_path.is_file():
        evidence.add(load_strict_json_object(plan_path).get("precision"))
    if evidence:
        if len(evidence) != 1 or not evidence <= {"q4", "q8"}:
            raise ValueError(f"Invalid or conflicting precision evidence in {bundle_dir}: {evidence}")
        return evidence.pop()
    raise ValueError(
        f"cannot infer precision from {bundle_dir}; pass precision='q4' or 'q8' explicitly"
    )


def _has_compiled_payload(mlmodelc_dir: Path) -> bool:
    return (mlmodelc_dir / "model.mil").is_file() or (mlmodelc_dir / "coremldata.bin").is_file()


def _multifunc_buckets(mlmodelc_dir: Path) -> set[int]:
    """Extracts exposed `t<N>` bucket capacities from a MultiFunction `.mlmodelc` directory."""
    mil_path = mlmodelc_dir / "model.mil"
    if mil_path.is_file():
        buckets: set[int] = set()
        for line in mil_path.read_text(encoding="utf-8").splitlines():
            stripped = line.lstrip()
            if stripped.startswith("func t"):
                tok = stripped[5:].split("(", 1)[0].split("<", 1)[0].split(None, 1)[0]
                if (cap := _parse_bucket_fn_name(tok)) is not None:
                    buckets.add(cap)
        if buckets:
            return buckets
    meta_path = mlmodelc_dir / "metadata.json"
    if meta_path.is_file():
        raw = json.loads(meta_path.read_text(encoding="utf-8"))
        entries = raw if isinstance(raw, list) else [raw]
        buckets = set()
        for entry in entries:
            if not isinstance(entry, Mapping):
                continue
            for fn in entry.get("functions", []):
                if isinstance(fn, Mapping):
                    cap = _parse_bucket_fn_name(str(fn.get("name", "")))
                    if cap is not None:
                        buckets.add(cap)
        if buckets:
            return buckets
    raise ValueError(f"MultiFunction encoder bundle {mlmodelc_dir.name} exposes no t<N> functions")


def _detect_encoder_topology(bundle_dir: Path) -> tuple[str, int, list[int]]:
    """Detects `(encoder_layout, stages, buckets)` from `.mlmodelc` subdirs; fails loudly on gaps/orphans."""
    staged_by_bucket: dict[int, set[int]] = {}
    multifunc_staged: dict[int, set[int]] = {}
    single_buckets: set[int] = set()
    multifunc_single_buckets: set[int] = set()

    for child in sorted(bundle_dir.iterdir()):
        if not child.is_dir():
            continue
        if child.is_symlink():
            raise ValueError(f"symlinked directory not permitted in release bundle: {child.name}")
        staged_parsed = _parse_staged_encoder_name(child.name)
        if staged_parsed is not None:
            stage_idx, bucket = staged_parsed
            if not _has_compiled_payload(child):
                raise ValueError(f"incomplete staged encoder bundle (missing model.mil/coremldata.bin): {child.name}")
            staged_by_bucket.setdefault(bucket, set()).add(stage_idx)
            continue
        mf_stage_idx = _parse_multifunc_staged_name(child.name)
        if mf_stage_idx is not None:
            if not _has_compiled_payload(child):
                raise ValueError(
                    f"incomplete MultiFunction staged encoder bundle (missing model.mil/coremldata.bin): {child.name}"
                )
            multifunc_staged[mf_stage_idx] = _multifunc_buckets(child)
            continue
        single_bucket = _parse_single_encoder_name(child.name)
        if single_bucket is not None:
            if not _has_compiled_payload(child):
                raise ValueError(f"incomplete encoder bundle (missing model.mil/coremldata.bin): {child.name}")
            single_buckets.add(single_bucket)
            continue
        if child.name == "encoder.mlmodelc":
            if not _has_compiled_payload(child):
                raise ValueError(
                    f"incomplete MultiFunction encoder bundle (missing model.mil/coremldata.bin): {child.name}"
                )
            multifunc_single_buckets.update(_multifunc_buckets(child))

    modes_present = sum(bool(x) for x in (staged_by_bucket, multifunc_staged, single_buckets, multifunc_single_buckets))
    if modes_present > 1:
        raise ValueError(f"mixed staged/single/MultiFunction encoders in {bundle_dir}")

    if multifunc_staged:
        expected_stages = set(range(len(multifunc_staged)))
        if len(expected_stages) < 2 or set(multifunc_staged) != expected_stages:
            raise ValueError(
                f"MultiFunction staged Cohere bundle in {bundle_dir} has non-contiguous stages: "
                f"{sorted(multifunc_staged)}"
            )
        ref_buckets = multifunc_staged[0]
        if 112 not in ref_buckets:
            raise ValueError(f"MultiFunction staged Cohere bundle in {bundle_dir} is missing required t112 function")
        for s_idx, bset in multifunc_staged.items():
            if bset != ref_buckets:
                raise ValueError(
                    f"MultiFunction stage {s_idx} buckets {sorted(bset)} differ from stage 0 {sorted(ref_buckets)}"
                )
        return "staged_chain", len(expected_stages), sorted(ref_buckets)

    if staged_by_bucket:
        if 112 not in staged_by_bucket:
            raise ValueError(f"staged Cohere bundle in {bundle_dir} is missing required t112 stages")
        expected_stages = set(range(len(staged_by_bucket[112])))
        if len(expected_stages) < 2 or staged_by_bucket[112] != expected_stages:
            raise ValueError(
                f"staged Cohere bundle in {bundle_dir} has non-contiguous t112 stages: "
                f"{sorted(staged_by_bucket[112])}"
            )
        for bucket, stages in staged_by_bucket.items():
            if stages != expected_stages:
                raise ValueError(
                    f"staged Cohere bundle in {bundle_dir} has mismatched stages for t{bucket}: "
                    f"{sorted(stages)} vs {sorted(expected_stages)}"
                )
        return "staged_chain", len(expected_stages), sorted(staged_by_bucket)

    if multifunc_single_buckets:
        if 112 not in multifunc_single_buckets:
            raise ValueError(f"MultiFunction Cohere bundle in {bundle_dir} is missing required t112 function")
        layout = "dual_bucket" if len(multifunc_single_buckets) > 1 else "single_bucket"
        return layout, 1, sorted(multifunc_single_buckets)

    if 112 not in single_buckets:
        raise ValueError(f"Cohere bundle in {bundle_dir} is missing required encoder_t112.mlmodelc")
    layout = "dual_bucket" if len(single_buckets) > 1 else "single_bucket"
    return layout, 1, sorted(single_buckets)


def build_cohere_bundle_manifest(bundle_dir: Path, *, precision: str | None = None) -> dict[str, Any]:
    """Builds a schema-v1 `bundle_manifest.json` dict for a compiled Cohere CoreML ANE bundle directory."""
    root = Path(bundle_dir)
    if not root.is_dir():
        raise FileNotFoundError(f"bundle directory does not exist: {root}")

    resolved_prec = _infer_precision(root, precision)
    head_file = "cpu_head.safetensors"
    vocab_file = "cohere_vocab.json"
    if not (root / head_file).is_file():
        raise ValueError(f"missing required Cohere head file: {root / head_file}")
    if not (root / vocab_file).is_file():
        raise ValueError(f"missing required Cohere vocab file: {root / vocab_file}")

    encoder_layout, stages, buckets = _detect_encoder_topology(root)

    files: dict[str, dict[str, Any]] = {}
    for dirpath, dirnames, filenames in os.walk(root, followlinks=False):
        dirnames.sort()
        filenames.sort()
        cur_dir = Path(dirpath)
        for dname in dirnames:
            dpath = cur_dir / dname
            if dpath.is_symlink():
                raise ValueError(f"symlink directory not permitted in bundle: {dpath.relative_to(root).as_posix()}")
        for fname in filenames:
            if fname in _IGNORED_BUNDLE_FILES:
                continue
            fpath = cur_dir / fname
            rel = fpath.relative_to(root).as_posix()
            if fpath.is_symlink():
                raise ValueError(f"symlink file not permitted in bundle: {rel}")
            if fname.endswith(".part") or fname.endswith(".tmp"):
                raise ValueError(f"temporary staging file present in bundle: {rel}")
            if not is_safe_manifest_rel_path(rel):
                raise ValueError(f"unsafe relative path in bundle: {rel!r}")
            size = fpath.stat().st_size
            if size <= 0:
                raise ValueError(f"empty file not permitted in bundle: {rel}")
            files[rel] = {
                "bytes": int(size),
                "sha256": sha256_file(fpath),
            }

    if not files:
        raise ValueError(f"no files found in bundle directory: {root}")

    head_header, _ = read_safetensors_header(root / head_file)
    head_meta = head_header.get("__metadata__")
    provenance: dict[str, Any] | None = None
    if isinstance(head_meta, Mapping) and DERIVED_META_KEY in head_meta:
        provenance = {"derived": True}
        src_sha = head_meta.get(SOURCE_SHA_META_KEY)
        if src_sha is not None and str(src_sha):
            provenance["source_sha256"] = str(src_sha)
        stage = head_meta.get(STAGE_META_KEY)
        if stage is not None and str(stage):
            provenance["stage"] = str(stage)

    manifest: dict[str, Any] = {
        "schema_version": BUNDLE_MANIFEST_SCHEMA_VERSION,
        "model_family": "cohere",
        "model_type": "cohere_asr_v2",
        "precision": resolved_prec,
        "encoder_layout": encoder_layout,
        "stages": stages,
        "buckets": buckets,
        "head_file": head_file,
        "vocab_file": vocab_file,
        "files": dict(sorted(files.items())),
    }
    if provenance is not None:
        manifest["provenance"] = provenance
    return manifest


def write_cohere_bundle_manifest(bundle_dir: Path, *, precision: str | None = None) -> dict[str, Any]:
    """Computes and atomically writes `bundle_manifest.json` inside `bundle_dir` with mode 0o644."""
    root = Path(bundle_dir)
    manifest = build_cohere_bundle_manifest(root, precision=precision)
    payload = json.dumps(manifest, indent=2) + "\n"
    dest_path = root / "bundle_manifest.json"
    tmp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=root,
            prefix=".bundle_manifest.json.",
            suffix=".tmp",
            delete=False,
        ) as handle:
            tmp_path = Path(handle.name)
            handle.write(payload)
            handle.flush()
            os.fsync(handle.fileno())
        os.chmod(tmp_path, 0o644)
        os.replace(tmp_path, dest_path)
    except BaseException:
        if tmp_path is not None and tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
        raise
    return manifest


def verify_cohere_bundle_manifest(
    bundle_dir: Path,
    manifest: Mapping[str, Any] | None = None,
    *,
    expected_precision: str | None = None,
) -> dict[str, Any]:
    """Verifies every entry in `bundle_manifest.json` (path safety, non-symlink, exact bytes, SHA-256, coverage)."""
    root = Path(bundle_dir)
    if manifest is None:
        manifest_path = root / "bundle_manifest.json"
        if manifest_path.is_symlink() or not manifest_path.is_file():
            raise ValueError(f"missing or invalid bundle_manifest.json in {root}")
        data: dict[str, Any] = load_strict_json_object(manifest_path)
    else:
        data = dict(manifest)

    schema_version = data.get("schema_version")
    if (
        isinstance(schema_version, bool)
        or not isinstance(schema_version, int)
        or schema_version != BUNDLE_MANIFEST_SCHEMA_VERSION
    ):
        raise ValueError(f"unsupported schema_version: {schema_version!r}")
    if data.get("model_family") not in ("cohere", "cohere_asr_v2"):
        raise ValueError(f"unexpected model_family: {data.get('model_family')!r}")
    prec = data.get("precision")
    if prec not in ("q4", "q8"):
        raise ValueError(f"invalid precision: {prec!r}")
    if expected_precision is not None and prec != expected_precision:
        raise ValueError(f"precision mismatch: manifest has {prec!r}, expected {expected_precision!r}")

    files = data.get("files")
    if not isinstance(files, Mapping) or not files:
        raise ValueError("bundle_manifest.json has missing or empty 'files' mapping")

    head_file = data.get("head_file")
    vocab_file = data.get("vocab_file")
    if not isinstance(head_file, str) or head_file not in files:
        raise ValueError("bundle_manifest.json missing head_file in 'files'")
    if not isinstance(vocab_file, str) or vocab_file not in files:
        raise ValueError("bundle_manifest.json missing vocab_file in 'files'")

    stages = data.get("stages", 1)
    if isinstance(stages, bool) or not isinstance(stages, int) or stages < 1 or stages > 32:
        raise ValueError(f"invalid stages count: {stages!r}")
    if "buckets" in data:
        buckets = data["buckets"]
        if (
            not isinstance(buckets, list)
            or not buckets
            or any(isinstance(b, bool) or not isinstance(b, int) or b <= 0 for b in buckets)
        ):
            raise ValueError(f"invalid buckets list: {buckets!r}")
    def _has_payload(prefix: str) -> bool:
        return f"{prefix}model.mil" in files or f"{prefix}coremldata.bin" in files

    if stages >= 2:
        for s in range(stages):
            if not _has_payload(f"encoder_s{s}_t112.mlmodelc/") and not _has_payload(f"encoder_s{s}.mlmodelc/"):
                raise ValueError(f"missing staged encoder payload for stage {s}")
    elif not _has_payload("encoder_t112.mlmodelc/") and not _has_payload("encoder.mlmodelc/"):
        raise ValueError("missing single-stage encoder_t112.mlmodelc payload")

    for rel_path, meta in files.items():
        if not isinstance(rel_path, str) or not is_safe_manifest_rel_path(rel_path):
            raise ValueError(f"unsafe relative path in manifest: {rel_path!r}")
        if not isinstance(meta, Mapping):
            raise ValueError(f"malformed entry metadata for {rel_path!r}")
        expected_bytes = meta.get("bytes")
        expected_sha = meta.get("sha256")
        if not isinstance(expected_bytes, int) or isinstance(expected_bytes, bool) or expected_bytes <= 0:
            raise ValueError(f"invalid byte length for {rel_path!r}: {expected_bytes!r}")
        if not isinstance(expected_sha, str) or not is_valid_sha256_hex(expected_sha):
            raise ValueError(f"invalid sha256 for {rel_path!r}: {expected_sha!r}")

        cur = root
        for seg in rel_path.split("/"):
            cur = cur / seg
            if cur.is_symlink():
                raise ValueError(f"symlink not permitted in bundle: {rel_path}")
        if not cur.is_file():
            raise ValueError(f"missing file listed in manifest: {rel_path}")
        actual_bytes = cur.stat().st_size
        if actual_bytes != expected_bytes:
            raise ValueError(f"size mismatch for {rel_path}: expected {expected_bytes}, got {actual_bytes}")
        actual_sha = sha256_file(cur)
        if actual_sha != expected_sha:
            raise ValueError(f"SHA-256 mismatch for {rel_path}: expected {expected_sha}, got {actual_sha}")

    untracked = find_untracked_bundle_files(root, files)
    if untracked:
        raise ValueError(f"untracked files present in bundle {root}: {untracked[:5]}")

    _infer_precision(root, prec)
    layout, actual_stages, actual_buckets = _detect_encoder_topology(root)
    if data.get("model_type") != "cohere_asr_v2" or data.get("encoder_layout") != layout:
        raise ValueError("Invalid model_type or encoder_layout")
    if stages != actual_stages or data.get("buckets") != actual_buckets:
        raise ValueError("Manifest stages or buckets disagree with compiled encoder topology")
    if "provenance" in data:
        prov = data["provenance"]
        if not isinstance(prov, Mapping) or not isinstance(prov.get("derived"), bool):
            raise ValueError(f"invalid provenance metadata: {prov!r}")
        if "source_sha256" in prov and (
            not isinstance(prov["source_sha256"], str) or not is_valid_sha256_hex(prov["source_sha256"])
        ):
            raise ValueError(f"invalid provenance source_sha256: {prov['source_sha256']!r}")
        if "stage" in prov and (not isinstance(prov["stage"], str) or not prov["stage"]):
            raise ValueError(f"invalid provenance stage: {prov['stage']!r}")
    return data


def _format_size(total_bytes: int) -> str:
    mib = total_bytes / (1024 * 1024)
    if mib >= 1024.0:
        return f"{total_bytes / (1024 * 1024 * 1024):.2f} GiB ({mib:,.1f} MiB)"
    return f"{mib:,.1f} MiB"


def render_cohere_hf_model_card(
    manifests: Mapping[str, Mapping[str, Any]],
    *,
    repo_id: str = COHERE_ANE_HF_REPO,
    source_2b_revision: str | None = None,
) -> str:
    """Renders an Apache-2.0 Hugging Face model card (`README.md`) citing upstream provenance and measured runs."""
    if not manifests:
        raise ValueError("render_cohere_hf_model_card requires at least one bundle manifest")

    lang_yaml = "\n".join(f"  - {code}" for code in sorted(COHERE_SUPPORTED_LANGUAGES))
    bundle_rows: list[str] = []
    bundle_order = ("coreml_q8", "coreml_q4")
    ordered_keys = [k for k in bundle_order if k in manifests] + [
        k for k in sorted(manifests) if k not in bundle_order
    ]

    cli_hint = {
        "coreml_q8": "*(retired; `ane-dictate download` ships unified `coreml_q4`)*",
        "coreml_q4": "`ane-dictate download --model cohere` (alias: `--model cohere-q4`)",
    }
    target_hint = {
        "coreml_q8": "Retired historical ref. (macOS)",
        "coreml_q4": "macOS (Apple silicon) & iOS (`>= 6 GB` RAM)",
    }

    for subdir in ordered_keys:
        m = manifests[subdir]
        files = m["files"]
        total_bytes = sum(int(entry["bytes"]) for entry in files.values())
        stages = int(m.get("stages", 1))
        buckets = ",".join(f"T={b}" for b in m.get("buckets", [112]))
        layout = f"{m.get('encoder_layout', 'single_bucket')} (`{stages}x`, `{buckets}`)"
        manifest_sha = hashlib.sha256((json.dumps(m, indent=2) + "\n").encode("utf-8")).hexdigest()[:12]
        bundle_rows.append(
            f"| `{subdir}/` | `{m['precision']}` | {layout} | {len(files)} | {_format_size(total_bytes)} | "
            f"`{manifest_sha}` | {target_hint.get(subdir, 'Apple silicon')} | {cli_hint.get(subdir, '')} |"
        )

    rev_2b = f" (revision `{source_2b_revision}`)" if source_2b_revision else ""

    derived_notes: list[str] = []
    for subdir in ordered_keys:
        prov = manifests[subdir].get("provenance")
        if isinstance(prov, Mapping) and prov.get("derived"):
            details: list[str] = []
            stage = prov.get("stage")
            if isinstance(stage, str) and stage:
                details.append(f"stage `{stage}`")
            src_sha = prov.get("source_sha256")
            if isinstance(src_sha, str) and src_sha:
                details.append(f"stock `source_sha256` `{src_sha}`")
            suffix = f" ({', '.join(details)})" if details else ""
            derived_notes.append(f"`{subdir}/`{suffix}")

    derived_provenance_line = ""
    if derived_notes:
        derived_provenance_line = (
            "- **Derived weight-space calibration:** "
            + "; ".join(derived_notes)
            + " exported from a calibrated checkpoint derived from the stock weights.\n"
        )

    bundle_table = "\n".join(bundle_rows)
    return (
        "---\n"
        "license: apache-2.0\n"
        "library_name: coreml\n"
        "pipeline_tag: automatic-speech-recognition\n"
        "base_model:\n"
        f"  - {COHERE_2B_REPO}\n"
        "language:\n"
        f"{lang_yaml}\n"
        "tags:\n"
        "  - coreml\n"
        "  - apple-neural-engine\n"
        "  - ane\n"
        "  - speech-recognition\n"
        "  - asr\n"
        "  - quantized\n"
        "  - on-device\n"
        "  - macos\n"
        "  - ios\n"
        "---\n\n"
        "# Cohere Transcribe 2.0 — Apple Neural Engine (CoreML) Bundles\n\n"
        "Pre-compiled, SHA-256-verified CoreML Apple Neural Engine (ANE) + CPU INT8 (`cohere_cpu_head_v2`) "
        f"deployment bundles for [`{COHERE_2B_REPO}`](https://huggingface.co/{COHERE_2B_REPO}) (`2.0B`, 48-layer "
        "FastConformer encoder + 8-layer GQA decoder), built for "
        "[**ane-dictate**](https://github.com/avion23/ane-dictate) on macOS and iOS (`0%` Metal GPU).\n\n"
        "## Provenance & License\n\n"
        f"- **Upstream 2.0B weights:** [`{COHERE_2B_REPO}`]"
        f"(https://huggingface.co/{COHERE_2B_REPO}){rev_2b} — Apache-2.0\n"
        f"{derived_provenance_line}"
        "- **Export & verification tooling:** [`avion23/ane-dictate`]"
        "(https://github.com/avion23/ane-dictate) — Apache-2.0\n"
        "- **License:** Released under the **Apache License 2.0**, matching the upstream Cohere "
        "Transcribe 2.0 checkpoint.\n\n"
        "## Hosted Bundles & Manifest Integrity\n\n"
        "Every bundle directory contains a canonical `bundle_manifest.json` (schema v1) listing exact byte "
        "sizes and FIPS 180-4 SHA-256 digests for every file. Both `ane-dictate` (macOS C++17) and iOS "
        "verify every downloaded file against `bundle_manifest.json` in a staging directory before atomic "
        "rename.\n\n"
        "| Bundle Path | Precision | Encoder Layout | Files | Total Size | Manifest SHA-256 (prefix) "
        "| Target | Download Command |\n"
        "|---|---|---|---:|---:|---|---|---|\n"
        f"{bundle_table}\n\n"
        "## Quickstart (`ane-dictate`)\n\n"
        "```sh\n"
        "# macOS optimal (2.0B Q8, 3x16L staged ANE + 8L Matrix8 CPU decoder):\n"
        "ane-dictate download --model cohere\n\n"
        "# Compact 2.0B Q4 (3-tier FP16/Q8/W4_LUT ANE):\n"
        "ane-dictate download --model cohere-q4\n"
        "```\n\n"
        "## Measured Hardware Benchmarks (2026-12-14)\n\n"
        "Reference measurements on Apple silicon via `ane-dictate` "
        "(`bench/latency.py` warm medians on `short_en` `5.6 s` / `long_en` `17.9 s`, "
        "`ane-weights eval quality --snr-sweep` 67-clip SNR-sweep across `N = 1,301` reference words with "
        "`0` non-speech insertions, and 598-clip multilingual `locked_strat600` across `N = 11,949` "
        "OpenASR words, `0%` GPU):\n\n"
        "| Hardware & Bundle | ANE Ops Scheduled | Warm Load | `short_en` (`5.6 s`) | "
        "`long_en` (`17.9 s`) | Peak Footprint | Verified OpenASR WER (`batch`) |\n"
        "|---|---:|---:|---:|---:|---:|---:|\n"
        "| **M4 Max — `coreml_q8`** (`2.0B`, `3x16L`, `FP16=23`, `Q8=361`) | "
        "**`5,583 / 5,583`** (`100%`) | `261 ms` | **`46.75 ms`** | **`131.95 ms`** | `60-76 MB` | "
        "`eval_quality_v1`: **`4.30%`** *(raw `5.76%`, norm `4.30%`; 95% BCa vs `q4`: `[-1.38, -0.31]`)*; "
        "`locked_strat600`: **`4.81%`** *(raw `5.05%`, norm `4.95%`)* |\n"
        "| **M4 Max — `coreml_q4`** (`2.0B`, `3x16L`, `FP16=15`, `Q8=34`, `W4=335`) | "
        "**`5,583 / 5,583`** (`100%`) | `239 ms` | **`46.90 ms`** | **`136.60 ms`** | `60-74 MB` | "
        "`eval_quality_v1`: **`5.07%`** *(raw `6.53%`, norm `5.07%`)*; "
        "`locked_strat600`: **`4.83%`** *(raw `5.11%`, norm `4.98%`)* |\n"
        "| **iPhone 14 Pro Max (`A16`) — `coreml_q4`** (`2.0B`, pre-`pw2`-gauge capture) | "
        "`5,535 / 5,535` (`100%`) | `412.7 ms` | **`149.98 ms`** *(5.855 s clip, `39.0x` RTFx)* | — | "
        "Jetsam-safe (`<= 1,280 MiB`) | `0.0%` on `sample_en` (`N = 17`, `0` crashes) |\n\n"
        "## Architecture Highlights\n\n"
        "- **100% ANE encoder scheduling (`enable_per_channel_scale=False`, `global_config=None`):** "
        "Zero CPU/GPU fallback ops across all stages and untouched exact FP16 RoPE `cos_tbl`/`sin_tbl` constants.\n"
        "- **ANE Q8 `x127` MAC & `|x_j| < 4,096` input pre-scale guards:** Protected high-activation ops "
        "(`fp8_scale >= 150`, or body `fp8_scale >= 1000`) stay in `FP16`, `SWIGLU_DOWN_GAUGE = 16.0` eliminates "
        "quadratic SwiGLU `|x_j| >= 4,096` overflows, and `PW2_DOWN_GAUGE = 4.0` adds `4x` input/MAC headroom "
        "across unprofiled Conformer `conv.pointwise_conv2` (`pw2`) ops.\n"
        "- **Zero-copy `mmap` `cohere_cpu_head_v2` Matrix8 decoder + `ANE || CPU` pipelining:** "
        "Pre-quantized per-row `I8` + `F32` scales with exact `F32` overrides for the 22 control/language "
        "embeddings (`SpecialEmbedTable`), zero dead `aux_ctc` tensors, and double-buffered multi-chunk "
        "`ANE[k+1] || P-core GQA decode[k]` overlap.\n"
        "- **Supported languages (14):** `ar`, `de`, `el`, `en`, `es`, `fr`, `it`, `ja`, `ko`, `nl`, "
        "`pl`, `pt`, `vi`, `zh` (plus automatic detection via `<|unklang|>`).\n\n"
        f"Repository: `https://huggingface.co/{repo_id}`\n"
    )


def prepare_cohere_hf_artifacts(
    *,
    q8_dir: Path | None = None,
    q4_dir: Path | None = None,
    readme_out: Path | None = None,
    write_manifests: bool = False,
    repo_id: str = COHERE_ANE_HF_REPO,
    source_2b_revision: str | None = None,
) -> dict[str, Any]:
    """Generates/verifies `bundle_manifest.json` for each supplied Cohere bundle and renders the HF `README.md`."""
    specs: list[tuple[str, Path, str]] = []
    if q8_dir is not None:
        specs.append(("coreml_q8", Path(q8_dir), "q8"))
    if q4_dir is not None:
        specs.append(("coreml_q4", Path(q4_dir), "q4"))
    if not specs:
        raise ValueError("at least one of q8_dir or q4_dir must be provided")

    manifests: dict[str, dict[str, Any]] = {}
    for remote_subdir, local_dir, prec in specs:
        if write_manifests:
            manifest = write_cohere_bundle_manifest(local_dir, precision=prec)
        else:
            manifest = build_cohere_bundle_manifest(local_dir, precision=prec)
        verify_cohere_bundle_manifest(local_dir, manifest, expected_precision=prec)
        manifests[remote_subdir] = manifest

    model_card = render_cohere_hf_model_card(
        manifests,
        repo_id=repo_id,
        source_2b_revision=source_2b_revision,
    )
    if readme_out is not None:
        out_path = Path(readme_out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        tmp_path = out_path.with_suffix(out_path.suffix + ".tmp")
        tmp_path.write_text(model_card, encoding="utf-8")
        os.replace(tmp_path, out_path)

    return {
        "repo_id": repo_id,
        "bundles": {
            subdir: {
                "precision": m["precision"],
                "encoder_layout": m["encoder_layout"],
                "stages": m["stages"],
                "buckets": m["buckets"],
                "file_count": len(m["files"]),
                "total_bytes": sum(int(e["bytes"]) for e in m["files"].values()),
            }
            for subdir, m in manifests.items()
        },
        "manifests": manifests,
        "readme": model_card,
    }


def _read_optional_revision_file(path: Path) -> str | None:
    if not path.is_file():
        return None
    text = path.read_text(encoding="utf-8").strip()
    return text or None


def build_parser() -> argparse.ArgumentParser:
    """Builds CLI argument parser for `python -m ane_weights.cohere.hf_bundle`."""
    ap = argparse.ArgumentParser(
        description=(
            "Generate/verify SHA-256 bundle_manifest.json files and the Apache-2.0 Hugging Face "
            "README.md model card for avion23/cohere-transcribe-2.0-ane (no upload performed)."
        )
    )
    ap.add_argument("--q8-dir", type=Path, default=None, help="Path to 2.0B coreml_q8 bundle directory.")
    ap.add_argument("--q4-dir", type=Path, default=None, help="Path to 2.0B coreml_q4 bundle directory.")
    ap.add_argument("--write-manifests", action="store_true", help="Write bundle_manifest.json into each bundle dir.")
    ap.add_argument("--readme", type=Path, default=None, help="Output path for generated Hugging Face README.md.")
    ap.add_argument("--repo-id", default=COHERE_ANE_HF_REPO, help=f"Target HF repo id (default: {COHERE_ANE_HF_REPO}).")
    ap.add_argument("--source-2b-rev", default=None, help="Optional upstream Cohere 2.0B HF commit SHA.")
    ap.add_argument("--json", type=Path, default=None, help="Optional JSON summary output path.")
    return ap


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint for generating Cohere HF release manifests and model card locally."""
    args = build_parser().parse_args(argv)
    rev_2b = args.source_2b_rev
    if rev_2b is None:
        for cand in (args.q8_dir, args.q4_dir):
            if cand is not None:
                rev_2b = _read_optional_revision_file(cand.parent / "hf_revision.txt")
                if rev_2b:
                    break

    res = prepare_cohere_hf_artifacts(
        q8_dir=args.q8_dir,
        q4_dir=args.q4_dir,
        readme_out=args.readme,
        write_manifests=args.write_manifests,
        repo_id=args.repo_id,
        source_2b_revision=rev_2b,
    )
    for subdir, info in res["bundles"].items():
        print(
            f"[hf_bundle] {subdir}: precision={info['precision']} layout={info['encoder_layout']} "
            f"stages={info['stages']} files={info['file_count']} size={_format_size(info['total_bytes'])}"
        )
    if args.readme is not None:
        print(f"[hf_bundle] wrote model card -> {args.readme}")
    if args.json is not None:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        summary = {"repo_id": res["repo_id"], "bundles": res["bundles"]}
        args.json.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
        print(f"[hf_bundle] wrote summary -> {args.json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
