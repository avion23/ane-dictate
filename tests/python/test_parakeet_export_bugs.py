"""Regression tests for Parakeet CoreML export & Modal retrain bugs (#88).

Covers:
1. Wrong '!' token ID (7955 is Greek 'ό' U+03CC; actual '!' is 8020) in both
   `export/parakeet_coreml.py` and `scripts/modal_retrain_parakeet.py`, plus loud
   vocabulary verification against loaded SentencePiece pieces.
2. Inverted Stage-4 provenance guard in `export/parakeet_coreml.py` that ran
   `apply_hybrid_q4_gptq_head_gauge` on stock `model.stock.safetensors` instead
   of only on Stage-4 CMA-ES calibrated pipeline checkpoints.
"""

from __future__ import annotations

import ast
import importlib.util
import json
import math
import os
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from safetensors.numpy import save_file

from ane_weights.policy import Q4Policy, default_model_dir
from ane_weights.safetensors_io import DERIVED_META_KEY, STOCK_SAFETENSORS_NAME, load_vocab
from ane_weights.types import JOINT_DIM, OUTPUTS, PRED_DIM, VOCAB

REPO_ROOT = Path(__file__).resolve().parents[2]
EXPORT_SCRIPT = REPO_ROOT / "export" / "parakeet_coreml.py"
RETRAIN_SCRIPT = REPO_ROOT / "scripts" / "modal_retrain_parakeet.py"

EXPECTED_COMMA_ID = 7877
EXPECTED_DOT_ID = 7883
EXPECTED_GREEK_OMICRON_TONOS_ID = 7955  # 'ό' (U+03CC) — MUST NOT be modified as '!'
EXPECTED_QUESTION_ID = 7956
EXPECTED_EXCLAM_ID = 8020


def _load_export_parakeet_namespace(*names: str) -> dict[str, Any]:
    """Loads pure-Python symbols from export/parakeet_coreml.py without importing coremltools."""
    tree = ast.parse(EXPORT_SCRIPT.read_text(encoding="utf-8"))
    wanted = set(names)
    body = []
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name in wanted:
            body.append(node)
        elif isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id in wanted for t in node.targets):
            body.append(node)
        elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name) and node.target.id in wanted:
            body.append(node)
    namespace: dict[str, Any] = {
        "Path": Path,
        "Q4Policy": Q4Policy,
        "Sequence": Sequence,
        "json": json,
        "math": math,
        "np": np,
        "os": os,
    }
    exec(compile(ast.Module(body=body, type_ignores=[]), str(EXPORT_SCRIPT), "exec"), namespace)
    return namespace


def _load_modal_retrain_module() -> Any:
    """Imports scripts/modal_retrain_parakeet.py (modal is optional in local CI)."""
    spec = importlib.util.spec_from_file_location("modal_retrain_parakeet_under_test", RETRAIN_SCRIPT)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _make_valid_parakeet_pieces() -> list[str]:
    pieces = [f"tok_{i}" for i in range(VOCAB)]
    pieces[EXPECTED_COMMA_ID] = ","
    pieces[EXPECTED_DOT_ID] = "."
    pieces[EXPECTED_GREEK_OMICRON_TONOS_ID] = "ό"
    pieces[EXPECTED_QUESTION_ID] = "?"
    pieces[EXPECTED_EXCLAM_ID] = "!"
    return pieces


def _make_minimal_cpu_head_weights(seed: int = 20261211) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(seed)
    return {
        "joint.pred.weight": rng.normal(0.0, 0.1, (JOINT_DIM, PRED_DIM)).astype(np.float32),
        "joint.pred.bias": rng.normal(0.0, 0.05, (JOINT_DIM,)).astype(np.float32),
        "joint.joint_net.2.weight": rng.normal(0.0, 0.1, (OUTPUTS, JOINT_DIM)).astype(np.float32),
        "joint.joint_net.2.bias": rng.normal(0.0, 0.2, (OUTPUTS,)).astype(np.float32),
        # Non-CPU-head tensor should not be copied into the returned CPU head dict.
        "joint.enc.weight": rng.normal(0.0, 0.1, (JOINT_DIM, 1024)).astype(np.float32),
    }


def test_export_head_gauge_uses_exclam_8020_and_never_mutates_greek_omicron_7955() -> None:
    ns = _load_export_parakeet_namespace(
        "CPU_HEAD_PREFIXES",
        "TOK_COMMA",
        "TOK_DOT",
        "TOK_QUESTION",
        "TOK_EXCLAM",
        "PARAKEET_PUNCT_TOKEN_IDS",
        "resolve_parakeet_punct_tokens",
        "apply_hybrid_q4_gptq_head_gauge",
    )
    assert ns["TOK_COMMA"] == EXPECTED_COMMA_ID
    assert ns["TOK_DOT"] == EXPECTED_DOT_ID
    assert ns["TOK_QUESTION"] == EXPECTED_QUESTION_ID
    assert ns["TOK_EXCLAM"] == EXPECTED_EXCLAM_ID
    assert ns["PARAKEET_PUNCT_TOKEN_IDS"] == {
        ",": EXPECTED_COMMA_ID,
        ".": EXPECTED_DOT_ID,
        "?": EXPECTED_QUESTION_ID,
        "!": EXPECTED_EXCLAM_ID,
    }

    weights = _make_minimal_cpu_head_weights()
    pieces = _make_valid_parakeet_pieces()
    gauged = ns["apply_hybrid_q4_gptq_head_gauge"](weights, pieces=pieces)

    assert "joint.enc.weight" not in gauged
    orig_b = weights["joint.joint_net.2.bias"]
    orig_w = weights["joint.joint_net.2.weight"]
    new_b = gauged["joint.joint_net.2.bias"]
    new_w = gauged["joint.joint_net.2.weight"]

    # Verified punctuation & blank deltas
    assert new_b[EXPECTED_COMMA_ID] == pytest.approx(orig_b[EXPECTED_COMMA_ID] - 0.24, abs=1e-6)
    assert new_b[EXPECTED_DOT_ID] == pytest.approx(orig_b[EXPECTED_DOT_ID] - 0.15, abs=1e-6)
    assert new_b[EXPECTED_QUESTION_ID] == pytest.approx(orig_b[EXPECTED_QUESTION_ID] + 0.20, abs=1e-6)
    assert new_b[EXPECTED_EXCLAM_ID] == pytest.approx(orig_b[EXPECTED_EXCLAM_ID] + 0.10, abs=1e-6)
    assert new_b[VOCAB] == pytest.approx(orig_b[VOCAB] + 0.03, abs=1e-6)
    np.testing.assert_allclose(new_w[EXPECTED_QUESTION_ID], orig_w[EXPECTED_QUESTION_ID] * np.float32(1.08), rtol=1e-6)

    # Greek 'ό' (7955) MUST remain bit-exact untouched.
    assert new_b[EXPECTED_GREEK_OMICRON_TONOS_ID] == orig_b[EXPECTED_GREEK_OMICRON_TONOS_ID]
    np.testing.assert_array_equal(new_w[EXPECTED_GREEK_OMICRON_TONOS_ID], orig_w[EXPECTED_GREEK_OMICRON_TONOS_ID])

    # Pred scale matches exp(-0.06)
    s_pred = np.float32(math.exp(-0.06))
    np.testing.assert_allclose(gauged["joint.pred.weight"], weights["joint.pred.weight"] * s_pred, rtol=1e-6)
    np.testing.assert_allclose(gauged["joint.pred.bias"], weights["joint.pred.bias"] * s_pred, rtol=1e-6)


def test_export_head_gauge_fails_loudly_on_vocab_mismatch_or_short_tensors() -> None:
    ns = _load_export_parakeet_namespace(
        "CPU_HEAD_PREFIXES",
        "TOK_COMMA",
        "TOK_DOT",
        "TOK_QUESTION",
        "TOK_EXCLAM",
        "PARAKEET_PUNCT_TOKEN_IDS",
        "resolve_parakeet_punct_tokens",
        "apply_hybrid_q4_gptq_head_gauge",
    )
    weights = _make_minimal_cpu_head_weights()

    for tok_id, bad_piece in (
        (EXPECTED_EXCLAM_ID, "ό"),
        (EXPECTED_COMMA_ID, ";"),
        (EXPECTED_DOT_ID, ":"),
        (EXPECTED_QUESTION_ID, "!"),
    ):
        bad_pieces = _make_valid_parakeet_pieces()
        bad_pieces[tok_id] = bad_piece
        with pytest.raises(ValueError, match="vocab mismatch"):
            ns["apply_hybrid_q4_gptq_head_gauge"](weights, pieces=bad_pieces)

    # Truncated between '?' (7956) and '!' (8020): must fail loudly on '!' out of range.
    with pytest.raises(ValueError, match="too short"):
        ns["resolve_parakeet_punct_tokens"](_make_valid_parakeet_pieces()[:8000])

    short_weights = {
        **weights,
        "joint.joint_net.2.bias": np.zeros((8000,), dtype=np.float32),
        "joint.joint_net.2.weight": np.zeros((8000, JOINT_DIM), dtype=np.float32),
    }
    with pytest.raises(ValueError, match="too small"):
        ns["apply_hybrid_q4_gptq_head_gauge"](short_weights, pieces=_make_valid_parakeet_pieces())


def test_modal_retrain_uses_exclam_8020_validates_vocab_and_matches_export_gauge() -> None:
    mod = _load_modal_retrain_module()
    assert mod.TOK_COMMA == EXPECTED_COMMA_ID
    assert mod.TOK_DOT == EXPECTED_DOT_ID
    assert mod.TOK_QUESTION == EXPECTED_QUESTION_ID
    assert mod.TOK_EXCLAM == EXPECTED_EXCLAM_ID
    assert EXPECTED_GREEK_OMICRON_TONOS_ID not in mod.TERMINAL_PUNCT_TOKS
    assert mod.TERMINAL_PUNCT_TOKS == frozenset({EXPECTED_DOT_ID, EXPECTED_QUESTION_ID, EXPECTED_EXCLAM_ID})

    pieces = _make_valid_parakeet_pieces()
    assert mod.verify_punct_token_ids(pieces) == {
        ",": EXPECTED_COMMA_ID,
        ".": EXPECTED_DOT_ID,
        "?": EXPECTED_QUESTION_ID,
        "!": EXPECTED_EXCLAM_ID,
    }

    bad_pieces = _make_valid_parakeet_pieces()
    bad_pieces[EXPECTED_EXCLAM_ID] = "ό"
    with pytest.raises(ValueError, match="vocab mismatch"):
        mod.apply_hybrid_q4_gptq_head_gauge_np(_make_minimal_cpu_head_weights(), pieces=bad_pieces)

    # Bit-exact parity between modal_retrain_parakeet.py and export/parakeet_coreml.py (post-FP16 roundtrip)
    weights = _make_minimal_cpu_head_weights(seed=77)
    retrain_gauged = mod.apply_hybrid_q4_gptq_head_gauge_np(weights, pieces=pieces)

    export_ns = _load_export_parakeet_namespace(
        "CPU_HEAD_PREFIXES",
        "TOK_COMMA",
        "TOK_DOT",
        "TOK_QUESTION",
        "TOK_EXCLAM",
        "PARAKEET_PUNCT_TOKEN_IDS",
        "resolve_parakeet_punct_tokens",
        "apply_hybrid_q4_gptq_head_gauge",
    )
    export_gauged = export_ns["apply_hybrid_q4_gptq_head_gauge"](weights, pieces=pieces)
    for key, val in export_gauged.items():
        expected_f16_rt = val.astype(np.float16).astype(np.float32)
        np.testing.assert_array_equal(retrain_gauged[key], expected_f16_rt)

    # Greek 'ό' (7955) must not receive the +0.10 shift in modal_retrain_parakeet either.
    orig_7955 = weights["joint.joint_net.2.bias"][EXPECTED_GREEK_OMICRON_TONOS_ID]
    orig_7955_f16 = orig_7955.astype(np.float16).astype(np.float32)
    assert retrain_gauged["joint.joint_net.2.bias"][EXPECTED_GREEK_OMICRON_TONOS_ID] == orig_7955_f16
    assert retrain_gauged["joint.joint_net.2.bias"][EXPECTED_EXCLAM_ID] == pytest.approx(
        weights["joint.joint_net.2.bias"][EXPECTED_EXCLAM_ID] + 0.10, abs=2e-3
    )


def test_real_on_disk_parakeet_vocab_matches_verified_punct_ids() -> None:
    vocab_dir = default_model_dir()
    if not (vocab_dir / "tokenizer.vocab").is_file():
        pytest.skip(f"No local Parakeet tokenizer.vocab at {vocab_dir}")
    pieces = load_vocab(vocab_dir)
    assert pieces[EXPECTED_GREEK_OMICRON_TONOS_ID] == "ό"
    assert pieces[EXPECTED_EXCLAM_ID] == "!"

    export_ns = _load_export_parakeet_namespace(
        "TOK_COMMA",
        "TOK_DOT",
        "TOK_QUESTION",
        "TOK_EXCLAM",
        "PARAKEET_PUNCT_TOKEN_IDS",
        "resolve_parakeet_punct_tokens",
    )
    resolved = export_ns["resolve_parakeet_punct_tokens"](pieces)
    assert resolved == {
        ",": EXPECTED_COMMA_ID,
        ".": EXPECTED_DOT_ID,
        "?": EXPECTED_QUESTION_ID,
        "!": EXPECTED_EXCLAM_ID,
    }
    mod = _load_modal_retrain_module()
    assert mod.verify_punct_token_ids(pieces) == resolved


def test_provenance_guard_skips_stock_and_only_gauges_stage4_cma_es_calibrated_checkpoints() -> None:
    ns = _load_export_parakeet_namespace(
        "pipeline_report_has_cma_es_head_calibration",
        "should_apply_hybrid_q4_head_gauge",
    )
    has_cma = ns["pipeline_report_has_cma_es_head_calibration"]
    should_gauge = ns["should_apply_hybrid_q4_head_gauge"]

    # Stock checkpoint (pipeline_head_calibrated=False): MUST NOT run Stage-4 counter-patch!
    assert (
        should_gauge(
            precision="q4",
            q4_policy=Q4Policy.HYBRID.value,
            calibrate_head=False,
            pipeline_head_calibrated=False,
        )
        is False
    )

    # Stage-4 CMA-ES calibrated pipeline checkpoint: SHOULD run Stage-4 counter-patch when not recalibrating head.
    assert (
        should_gauge(
            precision="q4",
            q4_policy=Q4Policy.HYBRID.value,
            calibrate_head=False,
            pipeline_head_calibrated=True,
        )
        is True
    )

    # Explicit --calibrate-head, non-q4, or legacy q4 policy: MUST NOT run hardcoded head gauge.
    assert (
        should_gauge(
            precision="q4",
            q4_policy=Q4Policy.HYBRID.value,
            calibrate_head=True,
            pipeline_head_calibrated=True,
        )
        is False
    )
    assert (
        should_gauge(
            precision="q8",
            q4_policy=Q4Policy.HYBRID.value,
            calibrate_head=False,
            pipeline_head_calibrated=True,
        )
        is False
    )
    assert (
        should_gauge(
            precision="q4",
            q4_policy=Q4Policy.LEGACY.value,
            calibrate_head=False,
            pipeline_head_calibrated=True,
        )
        is False
    )

    # Pipeline report parsing: only KEPT cma_es_head_refinement (or legacy stage-only entry) counts.
    breath_kept = {
        "stage": "disfluency_and_head_calibration",
        "step": "suppress_breath_subspace",
        "decision": "KEPT",
    }
    assert (
        has_cma(
            {
                "ok": True,
                "results": [
                    breath_kept,
                    {"stage": "disfluency_and_head_calibration", "step": "cma_es_head_refinement", "decision": "KEPT"},
                ],
            }
        )
        is True
    )
    assert (
        has_cma(
            {
                "ok": True,
                "results": [
                    breath_kept,
                    {
                        "stage": "disfluency_and_head_calibration",
                        "step": "cma_es_head_refinement",
                        "decision": "ROLLED_BACK",
                    },
                ],
            }
        )
        is False
    )
    assert (
        has_cma(
            {
                "ok": True,
                "results": [
                    {"stage": "disfluency_and_head_calibration", "decision": "KEPT"},
                ],
            }
        )
        is True
    )
    assert has_cma({"ok": True, "results": []}) is False


def test_resolve_export_source_sets_pipeline_head_calibrated_correctly(tmp_path: Path) -> None:
    ns = _load_export_parakeet_namespace(
        "pipeline_report_has_cma_es_head_calibration",
        "resolve_export_source",
    )
    resolve_export_source = ns["resolve_export_source"]

    # 1. Clean stock checkpoint (direct export): pipeline_head_calibrated MUST be False.
    stock_dir = tmp_path / "stock_model"
    stock_dir.mkdir()
    stock_st = stock_dir / STOCK_SAFETENSORS_NAME
    save_file({"joint.enc.weight": np.ones((2, 2), dtype=np.float32)}, str(stock_st))
    m_dir, st_path, calibrated = resolve_export_source(
        model=str(stock_dir), from_pipeline=None, allow_pipeline_stage=False
    )
    assert m_dir == stock_dir.resolve()
    assert st_path == stock_st.resolve()
    assert calibrated is False

    # 2. Internal --allow-pipeline-stage (used for _stock_on_device_baseline & Stage 5): MUST NOT default to True.
    m_dir2, st_path2, calibrated2 = resolve_export_source(
        model=str(stock_dir), from_pipeline=None, allow_pipeline_stage=True
    )
    assert m_dir2 == stock_dir.resolve()
    assert st_path2 == stock_st.resolve()
    assert calibrated2 is False

    # 3. Direct export of derived checkpoint without --from-pipeline MUST still fail loudly.
    derived_dir = tmp_path / "derived_model"
    derived_dir.mkdir()
    derived_st = derived_dir / "model.safetensors"
    save_file(
        {"joint.enc.weight": np.ones((2, 2), dtype=np.float32)},
        str(derived_st),
        metadata={DERIVED_META_KEY: "1"},
    )
    with pytest.raises(ValueError, match="Refusing to export derived checkpoint"):
        resolve_export_source(model=str(derived_dir), from_pipeline=None, allow_pipeline_stage=False)

    # 4. Verified --from-pipeline with Stage-4 CMA-ES KEPT -> pipeline_head_calibrated == True.
    pipe_dir = tmp_path / "pipe_kept"
    final_dir = pipe_dir / "final"
    final_dir.mkdir(parents=True)
    final_st = final_dir / "model.safetensors"
    save_file({"joint.enc.weight": np.ones((2, 2), dtype=np.float32)}, str(final_st))
    (pipe_dir / "pipeline_report.json").write_text(
        json.dumps(
            {
                "ok": True,
                "final_checkpoint": str(final_dir),
                "results": [
                    {"stage": "disfluency_and_head_calibration", "step": "cma_es_head_refinement", "decision": "KEPT"}
                ],
            }
        ),
        encoding="utf-8",
    )
    p_dir, p_st, p_cal = resolve_export_source(model="", from_pipeline=str(pipe_dir), allow_pipeline_stage=False)
    assert p_dir == final_dir.resolve()
    assert p_st == final_st.resolve()
    assert p_cal is True

    # 5. Verified --from-pipeline where Stage-4 CMA-ES was ROLLED_BACK -> pipeline_head_calibrated == False.
    pipe_rb = tmp_path / "pipe_rb"
    final_rb = pipe_rb / "final"
    final_rb.mkdir(parents=True)
    save_file({"joint.enc.weight": np.ones((2, 2), dtype=np.float32)}, str(final_rb / "model.safetensors"))
    (pipe_rb / "pipeline_report.json").write_text(
        json.dumps(
            {
                "ok": True,
                "final_checkpoint": str(final_rb),
                "results": [
                    {
                        "stage": "disfluency_and_head_calibration",
                        "step": "suppress_breath_subspace",
                        "decision": "KEPT",
                    },
                    {
                        "stage": "disfluency_and_head_calibration",
                        "step": "cma_es_head_refinement",
                        "decision": "ROLLED_BACK",
                    },
                ],
            }
        ),
        encoding="utf-8",
    )
    _, _, rb_cal = resolve_export_source(model="", from_pipeline=str(pipe_rb), allow_pipeline_stage=False)
    assert rb_cal is False


def test_export_main_has_no_inverted_provenance_guard_and_verifies_vocab() -> None:
    """Static guard ensuring main() wires the non-inverted provenance policy and passes loaded vocab pieces."""
    source = EXPORT_SCRIPT.read_text(encoding="utf-8")
    assert "not pipeline_head_calibrated" not in source
    assert "7955" not in source or "Greek" in source
    tree = ast.parse(source)
    main_fn = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "main")
    calls = [
        node
        for node in ast.walk(main_fn)
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
    ]
    call_names = {c.func.id for c in calls}
    assert "resolve_export_source" in call_names
    assert "should_apply_hybrid_q4_head_gauge" in call_names
    gauge_calls = [c for c in calls if c.func.id == "apply_hybrid_q4_gptq_head_gauge"]
    assert len(gauge_calls) == 1
    assert any(kw.arg == "pieces" for kw in gauge_calls[0].keywords)
