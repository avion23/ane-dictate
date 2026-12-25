"""Unit tests for Cohere Transcribe 2.0 HF bundle_manifest.json & Apache-2.0 model card generator."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from ane_weights.cohere import (
    COHERE_2B_REPO,
    COHERE_ANE_HF_REPO,
    CohereAsrAdapter,
    build_cohere_bundle_manifest,
    is_safe_manifest_rel_path,
    is_valid_sha256_hex,
    prepare_cohere_hf_artifacts,
    render_cohere_hf_model_card,
    verify_cohere_bundle_manifest,
    write_cohere_bundle_manifest,
)
from ane_weights.cohere.hf_bundle import main as hf_bundle_main
from ane_weights.safetensors_io import (
    DERIVED_META_KEY,
    derived_safetensors_metadata,
    save_safetensors_numpy,
)


def _write_synthetic_cpu_head(
    path: Path,
    *,
    payload: float = 1.0,
    metadata: dict[str, str] | None = None,
) -> None:
    save_safetensors_numpy(
        path,
        {"dummy": np.array([payload], dtype=np.float32)},
        metadata=metadata,
    )


def _make_synthetic_staged_bundle(
    bundle_dir: Path,
    *,
    stages: int = 3,
    head_metadata: dict[str, str] | None = None,
) -> Path:
    bundle_dir.mkdir(parents=True, exist_ok=True)
    _write_synthetic_cpu_head(bundle_dir / "cpu_head.safetensors", payload=1.0, metadata=head_metadata)
    (bundle_dir / "cohere_vocab.json").write_text('{"model_type":"cohere_asr_v2","pieces":["a"]}\n', encoding="utf-8")
    precision = "q4" if bundle_dir.name == "coreml_q4" else "q8"
    (bundle_dir / "plan_report.json").write_text(json.dumps({"precision": precision}), encoding="utf-8")
    for s in range(stages):
        sdir = bundle_dir / f"encoder_s{s}_t112.mlmodelc"
        (sdir / "weights").mkdir(parents=True, exist_ok=True)
        (sdir / "analytics").mkdir(parents=True, exist_ok=True)
        (sdir / "model.mil").write_text("program(1.3) { func main<ios18>() {} }\n", encoding="utf-8")
        (sdir / "coremldata.bin").write_bytes(b"coreml-meta")
        (sdir / "metadata.json").write_text('{"name":"enc"}\n', encoding="utf-8")
        (sdir / "weights" / "weight.bin").write_bytes(f"stage-{s}-weights".encode())
        (sdir / "analytics" / "coremldata.bin").write_bytes(b"analytics")
    return bundle_dir


def _make_synthetic_single_stage_bundle(
    bundle_dir: Path,
    *,
    buckets: tuple[int, ...] = (32, 112),
    head_metadata: dict[str, str] | None = None,
) -> Path:
    bundle_dir.mkdir(parents=True, exist_ok=True)
    _write_synthetic_cpu_head(bundle_dir / "cpu_head.safetensors", payload=2.0, metadata=head_metadata)
    (bundle_dir / "cohere_vocab.json").write_text('{"model_type":"cohere_asr_v2","pieces":["a"]}\n', encoding="utf-8")
    (bundle_dir / "plan_report.json").write_text('{"precision":"q4"}\n', encoding="utf-8")
    for b in buckets:
        bdir = bundle_dir / f"encoder_t{b}.mlmodelc"
        (bdir / "weights").mkdir(parents=True, exist_ok=True)
        (bdir / "model.mil").write_text("program(1.3) { func main<ios18>() {} }\n", encoding="utf-8")
        (bdir / "coremldata.bin").write_bytes(b"coreml-meta")
        (bdir / "weights" / "weight.bin").write_bytes(f"single-t{b}-weights".encode())
    return bundle_dir


def test_path_and_sha256_validators() -> None:
    assert is_safe_manifest_rel_path("cpu_head.safetensors")
    assert is_safe_manifest_rel_path("encoder_s0_t112.mlmodelc/weights/weight.bin")
    for bad in (
        "",
        "bundle_manifest.json",
        "/abs/path",
        "trailing/",
        "../escape",
        "a/../b",
        "a/./b",
        "a//b",
        "win\\path",
        "ctrl\nchar",
    ):
        assert not is_safe_manifest_rel_path(bad), f"expected unsafe: {bad!r}"

    assert is_valid_sha256_hex("0123456789abcdef" * 4)
    assert not is_valid_sha256_hex("0123456789ABCDEF" * 4)
    assert not is_valid_sha256_hex("a" * 63)
    assert not is_valid_sha256_hex("g" * 64)


def test_manifest_roundtrip_staged_and_single_stage(tmp_path: Path) -> None:
    q8_dir = _make_synthetic_staged_bundle(tmp_path / "cohere" / "coreml_q8", stages=3)
    q4_dir = _make_synthetic_staged_bundle(tmp_path / "cohere" / "coreml_q4", stages=3)
    single_dir = _make_synthetic_single_stage_bundle(tmp_path / "single" / "coreml_q4", buckets=(32, 112))

    m_q8 = write_cohere_bundle_manifest(q8_dir)
    m_q4 = write_cohere_bundle_manifest(q4_dir)
    m_single = write_cohere_bundle_manifest(single_dir)

    assert m_q8["schema_version"] == 1
    assert m_q8["model_family"] == "cohere"
    assert m_q8["model_type"] == "cohere_asr_v2"
    assert m_q8["precision"] == "q8"
    assert m_q8["encoder_layout"] == "staged_chain"
    assert m_q8["stages"] == 3
    assert m_q8["buckets"] == [112]
    assert "plan_report.json" in m_q8["files"]
    assert "bundle_manifest.json" not in m_q8["files"]
    assert list(m_q8["files"]) == sorted(m_q8["files"])

    assert m_q4["precision"] == "q4"
    assert m_single["precision"] == "q4"
    assert m_single["encoder_layout"] == "dual_bucket"
    assert m_single["stages"] == 1
    assert m_single["buckets"] == [32, 112]

    verify_cohere_bundle_manifest(q8_dir, expected_precision="q8")
    verify_cohere_bundle_manifest(q4_dir, expected_precision="q4")
    verify_cohere_bundle_manifest(single_dir, expected_precision="q4")

    # Precision mismatch fails loudly.
    with pytest.raises(ValueError, match="precision mismatch"):
        verify_cohere_bundle_manifest(q8_dir, expected_precision="q4")


def test_manifest_rejects_corruption_missing_traversal_and_symlinks(tmp_path: Path) -> None:
    q8_dir = _make_synthetic_staged_bundle(tmp_path / "coreml_q8", stages=3)
    manifest = write_cohere_bundle_manifest(q8_dir)

    # 1-byte checksum mismatch (same size).
    wpath = q8_dir / "encoder_s1_t112.mlmodelc" / "weights" / "weight.bin"
    orig = wpath.read_bytes()
    wpath.write_bytes(b"X" + orig[1:])
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        verify_cohere_bundle_manifest(q8_dir)
    wpath.write_bytes(orig)

    # Size mismatch.
    wpath.write_bytes(orig[:-1])
    with pytest.raises(ValueError, match="size mismatch"):
        verify_cohere_bundle_manifest(q8_dir)
    wpath.write_bytes(orig)

    # Missing file.
    wpath.unlink()
    with pytest.raises(ValueError, match="missing file"):
        verify_cohere_bundle_manifest(q8_dir)
    wpath.write_bytes(orig)

    # Path traversal in manifest.
    bad_manifest = json.loads(json.dumps(manifest))
    bad_manifest["files"]["../escape.bin"] = {"bytes": 4, "sha256": "a" * 64}
    with pytest.raises(ValueError, match="unsafe relative path"):
        verify_cohere_bundle_manifest(q8_dir, bad_manifest)

    # Symlink smuggling in bundle directory.
    outside = tmp_path / "outside.bin"
    outside.write_bytes(orig)
    wpath.unlink()
    wpath.symlink_to(outside)
    with pytest.raises(ValueError, match="symlink"):
        verify_cohere_bundle_manifest(q8_dir)
    with pytest.raises(ValueError, match="symlink"):
        build_cohere_bundle_manifest(q8_dir)
    wpath.unlink()
    wpath.write_bytes(orig)

    # Temporary .part file rejected during build.
    part = q8_dir / "cpu_head.safetensors.part"
    part.write_bytes(b"partial")
    with pytest.raises(ValueError, match="temporary staging file"):
        build_cohere_bundle_manifest(q8_dir)
    part.unlink()

    # Untracked extra file rejected during verification.
    stray = q8_dir / "stray.bin"
    stray.write_bytes(b"extra")
    with pytest.raises(ValueError, match="untracked files"):
        verify_cohere_bundle_manifest(q8_dir)
    stray.unlink()

    # Python bool is rejected for schema_version, stages, and buckets (True == 1 in Python).
    bad_schema = json.loads(json.dumps(manifest))
    bad_schema["schema_version"] = True
    with pytest.raises(ValueError, match="schema_version"):
        verify_cohere_bundle_manifest(q8_dir, bad_schema)

    bad_stages = json.loads(json.dumps(manifest))
    bad_stages["stages"] = True
    with pytest.raises(ValueError, match="stages"):
        verify_cohere_bundle_manifest(q8_dir, bad_stages)

    bad_buckets = json.loads(json.dumps(manifest))
    bad_buckets["buckets"] = [True]
    with pytest.raises(ValueError, match="buckets"):
        verify_cohere_bundle_manifest(q8_dir, bad_buckets)

    # Duplicate JSON keys in bundle_manifest.json are rejected.
    orig_manifest_text = (q8_dir / "bundle_manifest.json").read_text(encoding="utf-8")
    dup_text = orig_manifest_text.replace('"schema_version": 1,', '"schema_version": 99,\n  "schema_version": 1,', 1)
    (q8_dir / "bundle_manifest.json").write_text(dup_text, encoding="utf-8")
    with pytest.raises(ValueError, match="duplicate JSON key"):
        verify_cohere_bundle_manifest(q8_dir)
    (q8_dir / "bundle_manifest.json").write_text(orig_manifest_text, encoding="utf-8")


def test_prepare_hf_artifacts_and_apache2_model_card_cli(tmp_path: Path) -> None:
    q8_dir = _make_synthetic_staged_bundle(tmp_path / "cohere" / "coreml_q8", stages=3)
    q4_dir = _make_synthetic_staged_bundle(tmp_path / "cohere" / "coreml_q4", stages=3)
    (tmp_path / "cohere" / "hf_revision.txt").write_text("48365bd792a8542f8a833ee468c261106a9dc80d\n", encoding="utf-8")

    readme_path = tmp_path / "hf_stage" / "README.md"
    summary_path = tmp_path / "hf_stage" / "summary.json"
    rc = hf_bundle_main(
        [
            "--q8-dir",
            str(q8_dir),
            "--q4-dir",
            str(q4_dir),
            "--write-manifests",
            "--readme",
            str(readme_path),
            "--json",
            str(summary_path),
        ]
    )
    assert rc == 0
    assert (q8_dir / "bundle_manifest.json").is_file()
    assert (q4_dir / "bundle_manifest.json").is_file()
    assert readme_path.is_file()
    assert summary_path.is_file()

    card = readme_path.read_text(encoding="utf-8")
    assert "license: apache-2.0" in card
    assert COHERE_2B_REPO in card
    assert COHERE_ANE_HF_REPO in card
    assert "48365bd792a8542f8a833ee468c261106a9dc80d" in card
    assert "`coreml_q8/`" in card
    assert "`coreml_q4/`" in card
    assert "5,583 / 5,583" in card
    assert "SWIGLU_DOWN_GAUGE = 16.0" in card and "PW2_DOWN_GAUGE = 4.0" in card
    assert "4.30%" in card and "5.07%" in card
    assert "4.81%" in card and "4.83%" in card
    assert "46.75 ms" in card and "131.95 ms" in card
    assert "149.98 ms" in card and "39.0x" in card
    assert "ane-dictate download --model cohere" in card
    assert "ane-dictate download --model cohere-q4" in card

    # Direct API call matches rendered output.
    res = prepare_cohere_hf_artifacts(q8_dir=q8_dir, q4_dir=q4_dir)
    assert set(res["bundles"]) == {"coreml_q8", "coreml_q4"}
    assert "Apache License 2.0" in render_cohere_hf_model_card(res["manifests"])


def test_manifest_labels_must_match_artifacts(tmp_path: Path) -> None:
    root = _make_synthetic_single_stage_bundle(tmp_path / 'coreml_q4')
    with pytest.raises(ValueError, match='precision'):
        build_cohere_bundle_manifest(root, precision='q8')
    manifest = build_cohere_bundle_manifest(root)
    for change in ({'buckets': [112, 113]}, {'encoder_layout': 'invalid'}, {'model_type': 'other'}):
        with pytest.raises(ValueError):
            verify_cohere_bundle_manifest(root, {**manifest, **change})


def test_manifest_and_model_card_provenance_stock_vs_derived(tmp_path: Path) -> None:
    assert CohereAsrAdapter.__name__ == "CohereAsrAdapter"

    stock_dir = _make_synthetic_staged_bundle(
        tmp_path / "stock" / "coreml_q8",
        stages=3,
        head_metadata={"schema_version": "2", "quant_format": "matrix8"},
    )
    stock_manifest = write_cohere_bundle_manifest(stock_dir)
    assert "provenance" not in stock_manifest
    stock_on_disk = json.loads((stock_dir / "bundle_manifest.json").read_text(encoding="utf-8"))
    assert "provenance" not in stock_on_disk
    verify_cohere_bundle_manifest(stock_dir, expected_precision="q8")

    stock_card = render_cohere_hf_model_card({"coreml_q8": stock_manifest})
    assert "Derived weight-space calibration" not in stock_card

    stock_sha = "a" * 64
    stage = "cohere_weight_edit_nullspace"
    derived_meta = {"schema_version": "2", "quant_format": "matrix8"}
    derived_meta.update(derived_safetensors_metadata(stage, stock_sha))
    derived_dir = _make_synthetic_staged_bundle(
        tmp_path / "derived" / "coreml_q8",
        stages=3,
        head_metadata=derived_meta,
    )
    derived_manifest = write_cohere_bundle_manifest(derived_dir)
    assert derived_manifest["provenance"] == {
        "derived": True,
        "source_sha256": stock_sha,
        "stage": stage,
    }
    derived_on_disk = json.loads((derived_dir / "bundle_manifest.json").read_text(encoding="utf-8"))
    assert derived_on_disk["provenance"] == derived_manifest["provenance"]
    verify_cohere_bundle_manifest(derived_dir, expected_precision="q8")

    derived_card = render_cohere_hf_model_card({"coreml_q8": derived_manifest})
    assert "Derived weight-space calibration" in derived_card
    assert stock_sha in derived_card
    assert stage in derived_card

    # Fail-closed: any presence of ane_weights_derived marks provenance as derived.
    partial_dir = _make_synthetic_staged_bundle(
        tmp_path / "partial" / "coreml_q4",
        stages=3,
        head_metadata={DERIVED_META_KEY: "0"},
    )
    partial_manifest = write_cohere_bundle_manifest(partial_dir)
    assert partial_manifest["provenance"] == {"derived": True}
    verify_cohere_bundle_manifest(partial_dir, expected_precision="q4")


def test_cohere_exporter_unifies_manifest_writing_onto_hf_bundle() -> None:
    export_src = (
        Path(__file__).resolve().parents[2] / "python" / "ane_weights" / "cohere" / "exporter.py"
    ).read_text(encoding="utf-8")
    assert "write_cohere_bundle_manifest(out_dir, precision=precision)" in export_src
    assert "verify_cohere_bundle_manifest(out_dir, expected_precision=precision)" in export_src
    assert '"bundle_manifest.json"' not in export_src


def test_save_safetensors_numpy_validate_hook_atomic(tmp_path: Path) -> None:
    out_path = tmp_path / "head.safetensors"
    seen_tmp: list[Path] = []

    def fail_validate(tmp: Path) -> None:
        seen_tmp.append(tmp)
        assert tmp.is_file() and tmp != out_path
        raise ValueError("synthetic weight guard failure")

    with pytest.raises(ValueError, match="synthetic weight guard failure"):
        save_safetensors_numpy(
            out_path,
            {"w": np.array([1.0, 2.0], dtype=np.float32)},
            metadata={"b": "2", "a": "1"},
            validate=fail_validate,
        )
    assert len(seen_tmp) == 1
    assert not out_path.exists()
    assert not seen_tmp[0].exists()
    assert list(tmp_path.iterdir()) == []

    # Passing validate publishes atomically with mode 0o644 and sorted metadata.
    published: list[Path] = []
    digest = save_safetensors_numpy(
        out_path,
        {"w": np.array([3.0, 4.0], dtype=np.float32)},
        metadata={"b": "2", "a": "1"},
        validate=published.append,
    )
    assert len(published) == 1
    assert out_path.is_file()
    assert (out_path.stat().st_mode & 0o777) == 0o644
    assert len(digest) == 64
    raw = out_path.read_bytes()
    header_len = int.from_bytes(raw[:8], "little")
    header = json.loads(raw[8 : 8 + header_len].decode("utf-8"))
    assert list(header["__metadata__"].keys()) == ["a", "b"]
