"""Unit tests for MIL parser/auditor hardening and `export/cohere_coreml.py` fail-loud gates."""

from __future__ import annotations

import json
import struct
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from safetensors.numpy import save_file

from ane_weights.cohere import exporter as cohere_coreml
from ane_weights.cohere import pipeline as cohere_pipeline
from ane_weights.cohere.spec import COHERE_SUPPORTED_LANGUAGES
from ane_weights.mil_audit import audit_coreml_bundle_mil, parse_mil_functions


def _write_minimal_milblob_v2(blob_path: Path) -> None:
    """Writes a minimal valid MILBlob v2 file with one finite FP16 tensor."""
    blob_path.parent.mkdir(parents=True, exist_ok=True)
    payload = np.ones((4,), dtype="<f2").tobytes()
    header = struct.pack("<II", 1, 2) + bytes(56)
    data_start = 64 + 64
    meta = struct.pack("<IIQQQ", 0xDEADBEEF, 1, len(payload), data_start, 0) + bytes(32)
    blob_path.write_bytes(header + meta + payload)


def _write_minimal_mlmodelc(bundle_dir: Path, mil_text: str) -> Path:
    model_dir = bundle_dir / "encoder_t16.mlmodelc"
    (model_dir / "weights").mkdir(parents=True, exist_ok=True)
    (model_dir / "model.mil").write_text(mil_text, encoding="utf-8")
    _write_minimal_milblob_v2(model_dir / "weights" / "weight.bin")
    return model_dir / "model.mil"


def _make_minimal_export_model_dir(model_dir: Path) -> None:
    """Creates a minimal valid Cohere checkpoint directory (without `fp8_scales.safetensors`)."""
    model_dir.mkdir(parents=True, exist_ok=True)
    hf_cfg = {
        "model_type": "cohere_asr_v2",
        "encoder_config": {
            "hidden_size": 16,
            "num_hidden_layers": 2,
            "num_attention_heads": 2,
            "intermediate_size": 32,
            "conv_kernel_size": 5,
            "subsampling_factor": 8,
            "subsampling_conv_channels": 16,
            "num_mel_bins": 16,
            "rms_norm_eps": 2.44140625e-10,
            "rope_parameters": {"rope_theta": 10000.0},
        },
        "decoder_config": {
            "vocab_size": 64,
            "hidden_size": 16,
            "num_hidden_layers": 1,
            "num_attention_heads": 2,
            "num_key_value_heads": 2,
            "head_dim": 8,
            "intermediate_size": 32,
        },
        "alignment_head_config": {
            "word_timestamp_layer": 1,
            "vocab_size": 48,
            "word_boundary_layer": 1,
            "hidden_size": 16,
            "kernel_size": 3,
            "word_boundary_dilations": [1, 2, 4, 8],
        },
    }
    (model_dir / "config.json").write_text(json.dumps(hf_cfg), encoding="utf-8")
    controls = [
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
        *(f"<|{lang}|>" for lang in sorted(COHERE_SUPPORTED_LANGUAGES)),
    ]
    vocab = {f"tok_{i}": i for i in range(64)}
    for idx, tok in enumerate(controls):
        vocab.pop(f"tok_{idx}")
        vocab[tok] = idx
    for i in range(48, 56):
        vocab.pop(f"tok_{i}")
        vocab[f"<|spltoken{i}|>"] = i
    (model_dir / "tokenizer.json").write_text(
        json.dumps({"model": {"vocab": vocab}, "added_tokens": []}),
        encoding="utf-8",
    )
    rng = np.random.default_rng(1234)
    emb = rng.normal(0.0, 0.08, size=(64, 16)).astype(np.float32)
    unused_dir = np.ones((16,), dtype=np.float32) / 4.0
    for i in range(48, 56):
        emb[i] = unused_dir * 0.04
    for idx in range(len(controls)):
        v = rng.normal(0.0, 0.1, size=(16,)).astype(np.float32)
        v -= np.dot(v, unused_dir) * unused_dir
        emb[idx] = v / np.linalg.norm(v) * 0.35
    save_file(
        {"transf_decoder._decoder.embedding.token_embedding.weight": emb},
        str(model_dir / "model.stock.safetensors"),
        metadata={"residual_stream_scale": "64"},
    )


def test_parse_mil_functions_rejects_truncated_and_trailing_statements(tmp_path: Path) -> None:
    # 1. Truncated / unclosed function at EOF fails loudly instead of silently setting ret_var=None.
    truncated_with_op = tmp_path / "truncated_with_op.mil"
    truncated_with_op.write_text(
        'program(1.3)\n{\n  func main<ios18>(tensor<fp16, [1]> x) {\n'
        '    fp16 c = const()[name = string("c"), val = fp16(0x1.0p+0)];\n',
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="unclosed or truncated MIL function 'main'"):
        parse_mil_functions(truncated_with_op)

    truncated_empty = tmp_path / "truncated_empty.mil"
    truncated_empty.write_text(
        "program(1.3)\n{\n  func t32<ios18>(tensor<fp16, [1]> x) {\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="unclosed or truncated MIL function 't32'"):
        parse_mil_functions(truncated_empty)

    # 2. Trailing MIL statement outside a function fails loudly instead of overwriting `main`.
    trailing = tmp_path / "trailing.mil"
    trailing.write_text(
        'program(1.3)\n{\n  func main<ios18>(tensor<fp16, [1]> x) {\n'
        '    tensor<fp16, [1]> y = identity(x = x)[name = string("y")];\n'
        "  } -> (y);\n"
        "}\n"
        'fp16 extra = const()[name = string("extra"), val = fp16(0x1.0p+0)];\n',
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="outside function"):
        parse_mil_functions(trailing)

    # 3. Stray return brace outside function fails loudly.
    stray_ret = tmp_path / "stray_ret.mil"
    stray_ret.write_text("} -> (y);\n", encoding="utf-8")
    with pytest.raises(ValueError, match="outside function"):
        parse_mil_functions(stray_ret)

    # 4. Closing a MultiFunction block resets per-function state without mutating prior entries.
    mf_ok = tmp_path / "mf_ok.mil"
    mf_ok.write_text(
        "program(1.3)\n{\n"
        "  func t32<ios18>(tensor<fp16, [1]> x) {\n"
        '    tensor<fp16, [1]> a = identity(x = x)[name = string("op0")];\n'
        "  } -> (a);\n"
        "  func t112<ios18>(tensor<fp16, [1]> x) {\n"
        '    tensor<fp16, [1]> b = identity(x = x)[name = string("op0")];\n'
        "  } -> (b);\n"
        "}\n",
        encoding="utf-8",
    )
    fns = parse_mil_functions(mf_ok)
    assert set(fns) == {"t32", "t112"}
    assert fns["t32"][3] == "a" and list(fns["t32"][1]) == ["op0"]
    assert fns["t112"][3] == "b" and list(fns["t112"][1]) == ["op0"]


@pytest.mark.parametrize(
    "bad_body",
    [
        '    tensor<fp16, [1]> c = const()[name = string("c"), val = tensor<fp16, [1]>([nan])];\n',
        '    tensor<fp16, [1]> c = const()[name = string("c"), val = tensor<fp16, [1]>([inf])];\n',
        '    tensor<fp32, [2]> c = const()[name = string("c"), val = tensor<fp32, [2]>([1.0, -inf])];\n',
        (
            '    tensor<fp16, [2, 2]> c = const()[name = string("c"), '
            "val = tensor<fp16, [2, 2]>([[1.0, 2.0], [3.0, +nan]])];\n"
        ),
        '    tensor<fp16, [1]> c = const()[name = string("c"), val = tensor<fp16, [1]>([70000.0])];\n',
        '    tensor<fp16, [1]> y = add(x = x, y = tensor<fp16, [1]>([nan]))[name = string("y")];\n',
        '    tensor<fp16, [1]> y = add(x = x, y = fp16(inf))[name = string("y")];\n',
        "    [1.0, nan]\n",
        "    // unparsed inf token\n",
        "    x = unparsed_stmt(val = -inf)\n",
    ],
)
def test_mil_audit_rejects_inline_tensor_and_unparsed_nonfinite_literals(tmp_path: Path, bad_body: str) -> None:
    bundle = tmp_path / "bad_bundle"
    mil_text = (
        "program(1.3)\n{\n"
        "  func main<ios18>(tensor<fp16, [1]> x) {\n"
        f"{bad_body}"
        '    tensor<fp16, [1]> out = identity(x = x)[name = string("out")];\n'
        "  } -> (out);\n"
        "}\n"
    )
    mil_path = _write_minimal_mlmodelc(bundle, mil_text)
    with pytest.raises(ValueError, match="non-finite|overflowing"):
        parse_mil_functions(mil_path)
    with pytest.raises(ValueError, match="non-finite|overflowing"):
        audit_coreml_bundle_mil(bundle)


def test_mil_audit_allows_benign_substrings_and_finite_inline_tensors(tmp_path: Path) -> None:
    bundle = tmp_path / "ok_bundle"
    mil_text = (
        "program(1.3)\n{\n"
        "  // info maintenance finance\n"
        "  func main<ios18>(tensor<fp16, [1]> x) {\n"
        '    tensor<fp16, [2]> c = const()[name = string("info_const"), val = tensor<fp16, [2]>([0x1.0p+0, -2.5])];\n'
        '    tensor<fp16, [1]> out = identity(x = x)[name = string("maintenance_out")];\n'
        "  } -> (out);\n"
        "}\n"
    )
    _write_minimal_mlmodelc(bundle, mil_text)
    rep = audit_coreml_bundle_mil(bundle)
    assert rep["models_audited"] == ["encoder_t16.mlmodelc"]


def test_export_cohere_bundle_rejects_bad_multifunction_and_duplicate_buckets(tmp_path: Path) -> None:
    for buckets, mf, match in (
        ((112,), True, "at least 2 distinct"),
        ((112, 112), True, "Duplicate"),
        ((112, 112), False, "Duplicate"),
        ((), False, "positive integers"),
        ((0, 112), False, "positive integers"),
    ):
        with pytest.raises(ValueError, match=match):
            cohere_coreml.export_cohere_bundle(
                tmp_path,
                tmp_path / "out",
                buckets=buckets,
                multifunction=mf,
            )

    import os

    sub_env = dict(os.environ)
    py_root = str(Path(__file__).resolve().parents[2] / "python")
    sub_env["PYTHONPATH"] = f"{py_root}{os.pathsep}{sub_env['PYTHONPATH']}" if sub_env.get("PYTHONPATH") else py_root
    for cli_buckets in ("112", "112,112"):
        proc = subprocess.run(
            [
                sys.executable,
                "-m",
                "ane_weights.cohere.exporter",
                "--model",
                str(tmp_path),
                "--multifunction",
                "--buckets",
                cli_buckets,
            ],
            capture_output=True,
            text=True,
            check=False,
            env=sub_env,
        )
        assert proc.returncode != 0


def test_export_cohere_bundle_requires_fp8_scales_unless_opted_in(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    model_dir = tmp_path / "model"
    out_dir = tmp_path / "out"
    _make_minimal_export_model_dir(model_dir)

    with pytest.raises(FileNotFoundError, match="fp8_scales.safetensors"):
        cohere_coreml.export_cohere_bundle(model_dir, out_dir, buckets=(16,))

    # With allow_missing_fp8_scales=True, export proceeds past fp8_scales loading into cpu_head export.
    sentinel = RuntimeError("reached_cpu_head_export")

    def _stop_at_export(*_args: object, **_kwargs: object) -> object:
        raise sentinel

    monkeypatch.setattr(cohere_coreml, "export_cpu_head_and_vocab", _stop_at_export)
    with pytest.raises(RuntimeError, match="reached_cpu_head_export"):
        cohere_coreml.export_cohere_bundle(model_dir, out_dir, buckets=(16,), allow_missing_fp8_scales=True)

    # pipeline.py forwards allow_missing_fp8_scales=True to export_cohere_bundle.
    captured: dict[str, object] = {}

    def _fake_export(_m_dir: Path, _st_bundle: Path, **kwargs: object) -> dict[str, object]:
        captured.update(kwargs)
        raise sentinel

    monkeypatch.setattr(
        cohere_pipeline,
        "_load_exporter_module",
        lambda: SimpleNamespace(export_cohere_bundle=_fake_export, GptqMomentMode=lambda m: m),
    )
    with pytest.raises(RuntimeError, match="reached_cpu_head_export"):
        cohere_pipeline.run_cohere_pipeline(
            model_dir,
            tmp_path / "pipe_out",
            buckets=(112,),
            allow_missing_fp8_scales=True,
            skip_eval_gates=True,
        )
    assert captured.get("allow_missing_fp8_scales") is True


def test_multifunction_inspect_compute_plan_recurses_and_fails_on_missing_placement(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    captured_swift: list[str] = []

    def _fake_run_fail(cmd: list[str], **_kwargs: object) -> subprocess.CompletedProcess[str]:
        captured_swift.append(Path(cmd[1]).read_text(encoding="utf-8"))
        return subprocess.CompletedProcess(cmd, 1, stdout="", stderr="Missing compute placement for conv")

    monkeypatch.setattr(subprocess, "run", _fake_run_fail)
    with pytest.raises(RuntimeError, match="Missing compute placement for conv"):
        cohere_coreml.inspect_compute_plan(tmp_path / "encoder.mlmodelc", function_name="t32")

    assert len(captured_swift) == 1
    swift_src = captured_swift[0]
    assert "for sub in op.blocks" in swift_src
    assert 'kind != "const" && !kind.hasPrefix("constexpr_")' in swift_src
    assert "plan.deviceUsage(for: op)" in swift_src

    def _fake_run_cpu(cmd: list[str], **_kwargs: object) -> subprocess.CompletedProcess[str]:
        return subprocess.CompletedProcess(
            cmd,
            0,
            stdout="NON_ANE\tCPU\tl0_qkv\nTOTAL\t10\t9\t1\t0\n",
            stderr="",
        )

    monkeypatch.setattr(subprocess, "run", _fake_run_cpu)
    stats = cohere_coreml.inspect_compute_plan(tmp_path / "encoder.mlmodelc", function_name="t32")
    assert stats == {
        "total_ops": 10,
        "ane_ops": 9,
        "cpu_ops": 1,
        "gpu_ops": 0,
        "non_ane_ops": [{"op": "l0_qkv", "device": "CPU"}],
    }


def test_parse_mil_functions_tab_header_and_trailing_tokens(tmp_path: Path) -> None:
    from ane_weights.mil_audit import parse_mil_functions

    tab_mil = tmp_path / "tab.mil"
    tab_mil.write_text(
        'program(1.3)\n{\n  func\tmain<ios18>(tensor<fp16, [1]> x) {\n'
        '    tensor<fp16, [1]> y = identity(x = x)[name = string("y")];\n'
        '  } -> (y);\n}\n',
        encoding="utf-8",
    )
    funcs = parse_mil_functions(tab_mil)
    assert list(funcs.keys()) == ["main"]

    nested_mil = tmp_path / "nested.mil"
    nested_mil.write_text(
        'program(1.3)\n{\n  func main<ios18>(tensor<fp16, [1]> x) {\n'
        '    tensor<fp16, [1]> a = identity(x = x)[name = string("a")];\n'
        '  func\trogue<ios18>(tensor<fp16, [1]> z) {\n'
        '    tensor<fp16, [1]> b = identity(x = a)[name = string("b")];\n'
        '  } -> (b);\n}\n',
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="nested or unclosed"):
        parse_mil_functions(nested_mil)

    inline_mil = tmp_path / "inline.mil"
    inline_mil.write_text(
        "program(1.3)\n{\n"
        '  func main<ios18>(tensor<fp16, [1]> x) { tensor<fp16, [1]> y = identity(x = x)[name = string("y")];\n'
        "  } -> (y);\n}\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="outside function|unclosed"):
        parse_mil_functions(inline_mil)


def test_audit_mil_file_streaming_rejects_duplicate_blob_key_across_args_and_attrs(tmp_path: Path) -> None:
    from ane_weights.mil_audit import audit_mil_file_streaming

    mil_path = tmp_path / "dup_blob.mil"
    blob_ref = (
        'weight = tensor<fp16, [1]>(BLOBFILE('
        'path = string("@model_path/weights/weight.bin"), offset = uint64(64)))'
    )
    mil_path.write_text(
        "program(1.3)\n{\n"
        "  func main<ios18>(tensor<fp16, [1]> x) {\n"
        f'    tensor<fp16, [1]> y = add(x = x, {blob_ref})[name = string("y"), {blob_ref}];\n'
        "  } -> (y);\n}\n",
        encoding="utf-8",
    )
    records = {64: (1, 2, 128, 0)}
    with pytest.raises(ValueError, match="duplicate BLOBFILE key"):
        audit_mil_file_streaming(mil_path, records, "dup.mlmodelc")
