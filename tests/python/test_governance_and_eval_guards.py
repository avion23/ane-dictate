"""Regression tests for governance, provenance, FSM dry-run, and eval-clustering guards."""

from __future__ import annotations

from pathlib import Path

import pytest

from ane_weights import asr_stats
from ane_weights.cohere.pipeline import run_cohere_pipeline
from ane_weights.eval import multilingual as ml
from ane_weights.interp.checkpoint import sanitize_portable_paths, validate_weight_edit_manifest
from ane_weights.weight_guard_cli import (
    WeightHealEffect,
    WeightHealEvent,
    WeightHealState,
    weight_heal_step,
)


def test_skip_enc_layers_rejects_skip_eval_gates(tmp_path: Path) -> None:
    model_dir = tmp_path / "model"
    out_dir = tmp_path / "bundle"
    model_dir.mkdir()
    with pytest.raises(ValueError, match="skip_enc_layers"):
        run_cohere_pipeline(
            model_dir,
            out_dir,
            skip_enc_layers=[17, 19],
            skip_eval_gates=True,
        )
    # Bench-only (without eval_stream_bin WER gate) must also fail for layer-skipped candidates.
    fake_bench = tmp_path / "bench"
    fake_bench.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
    with pytest.raises(ValueError, match="skip_enc_layers"):
        run_cohere_pipeline(
            model_dir,
            out_dir,
            skip_enc_layers=[17, 19],
            bench_bin=fake_bench,
            skip_eval_gates=False,
        )


def test_weight_heal_dry_run_never_commits_receipt() -> None:
    s1, e1 = weight_heal_step(WeightHealState.IDLE, WeightHealEvent.DIAGNOSE_REPAIRABLE)
    assert (s1, e1) == (WeightHealState.DIAGNOSED, WeightHealEffect.SYNTHESIZE_PLAN)
    s2, e2 = weight_heal_step(s1, WeightHealEvent.PLAN_READY)
    assert (s2, e2) == (WeightHealState.PLANNED, WeightHealEffect.EXECUTE_OPS)
    s3, e3 = weight_heal_step(s2, WeightHealEvent.DRY_RUN_COMPLETE)
    assert s3 == WeightHealState.DRY_RUN_DONE
    assert s3 != WeightHealState.VERIFIED_PASS
    assert e3 == WeightHealEffect.NONE


def test_validate_weight_edit_manifest_catches_paths_holdout_and_saturation() -> None:
    users_prefix = "/" + "Users" + "/"
    bad_manifest = {
        "source_checkpoint": f"{users_prefix}dev/model.safetensors",
        "output_checkpoint": "model.edited.safetensors",
        "tensors": {
            "dec.layers.5.mlp.down": {
                "nullspace_rank": -1,
                "trust_region_scale": 0.625,
            }
        },
        "extra": {
            "historical_scratch": f"{users_prefix}dev/.gemini/brain/abc/scratch/ckpt",
            "eval": {
                "heldout_ns_total": 2,
                "heldout_ns_by_mode": {"en_verbatim": 1, "de_clean": 0},
            },
        },
    }
    viols = validate_weight_edit_manifest(bad_manifest)
    assert any("non_portable_path:source_checkpoint" in v for v in viols)
    assert any("non_portable_path:extra.historical_scratch" in v for v in viols)
    assert any("heldout_ns_too_small:2<16" in v for v in viols)
    assert any("heldout_ns_mode_empty:de_clean" in v for v in viols)
    assert any("trust_region_saturated:dec.layers.5.mlp.down=0.6250" in v for v in viols)
    # Intentional ridge-mode sentinel must NEVER be flagged.
    assert not any("nullspace_rank" in v for v in viols)

    sanitized = sanitize_portable_paths(bad_manifest["extra"])
    assert sanitized["historical_scratch"] == "ckpt"
    # Non-path prose/URLs containing the substring must NOT be mangled.
    url_val = f"https://example.com{users_prefix}docs"
    assert sanitize_portable_paths({"url": url_val, "tup": (f"{users_prefix}dev/a.bin",)}) == {
        "url": url_val,
        "tup": ("a.bin",),
    }

    good_manifest = {
        "source_checkpoint": "model.stock.safetensors",
        "output_checkpoint": "model.safetensors",
        "tensors": {"dec.layers.5.mlp.down": {"nullspace_rank": -1, "trust_region_scale": 1.0}},
        "extra": {"eval": {"heldout_ns_total": 24, "heldout_ns_by_mode": {"en_verbatim": 12, "de_clean": 12}}},
    }
    assert validate_weight_edit_manifest(good_manifest) == []


def test_select_voices_strict_and_paired_cluster_id() -> None:
    voices = [ml.SayVoice(name="UnlistedCustom", locale="zz_ZZ", lang="fr")]
    # Legacy default still picks sorted fallback.
    assert ml.select_voices_by_language(voices, languages=("fr",))["fr"] == "UnlistedCustom"
    # Strict mode fails loudly instead of silently selecting an unpreferred voice.
    with pytest.raises(RuntimeError, match="No preferred voice"):
        ml.select_voices_by_language(voices, languages=("fr",), allow_unpreferred_fallback=False)

    row_a = {"cluster_id": "de:Anna"}
    row_b = {"cluster_id": "de:Anna"}
    assert asr_stats.paired_cluster_id(row_a, row_b, "lang_de_00") == "cluster_id:de:Anna"
