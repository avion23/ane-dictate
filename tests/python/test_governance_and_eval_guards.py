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
                "heldout_ns_by_mode": {"en_verbatim": 1, "de_clean": 0, "fr_clean": -1},
            },
        },
    }
    viols = validate_weight_edit_manifest(bad_manifest)
    assert any("non_portable_path:source_checkpoint" in v for v in viols)
    assert any("non_portable_path:extra.historical_scratch" in v for v in viols)
    assert any("heldout_ns_too_small:2<16" in v for v in viols)
    assert any("heldout_ns_mode_empty:de_clean" in v for v in viols)
    assert any("heldout_ns_mode_empty:fr_clean" in v for v in viols)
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


def test_14lang_calibration_manifest_and_leakage_audit(tmp_path: Path) -> None:
    import hashlib
    import json
    from collections import Counter

    import numpy as np

    from ane_weights import corpus_audit, gptq
    from ane_weights.audio import write_wav_f32
    from ane_weights.cohere.spec import COHERE_SUPPORTED_LANGUAGES

    assert set(gptq.CALIBRATION_LANGUAGES) == set(COHERE_SUPPORTED_LANGUAGES)
    assert len(gptq.CALIBRATION_LANGUAGES) == 14
    assert len(gptq.CALIBRATION_PROMPTS) == 20
    assert len(gptq.MULTILINGUAL_CALIBRATION_PROMPTS) == 42
    lang_counts = Counter(lang for lang, _, _ in gptq.MULTILINGUAL_CALIBRATION_PROMPTS)
    assert all(lang_counts[lang] == 3 for lang in COHERE_SUPPORTED_LANGUAGES)
    assert set(gptq.CALIBRATION_LOCALE_VOICES.keys()) == set(COHERE_SUPPORTED_LANGUAGES)

    full_sched = gptq.calibration_prompt_schedule()
    assert len(full_sched) == 62
    assert {lang for lang, _, _, _ in full_sched} == set(COHERE_SUPPORTED_LANGUAGES)

    # Generate all 62 clips (covers all 14 languages) with a synthetic stub and verify manifest.json SHA-256.
    calib_dir = tmp_path / "calib_14lang"

    def _stub_synth(text: str, wav_path: Path, voice: str | None, rate: int) -> np.ndarray:
        t = np.linspace(0.0, 0.5, 8000, dtype=np.float32)
        freq = 180.0 + (int(hashlib.sha256(text.encode("utf-8")).hexdigest()[:6], 16) % 600)
        return (0.15 * np.sin(2.0 * np.pi * freq * t)).astype(np.float32)

    gptq.generate_calibration_clips(calib_dir, num_clips=None, seed=123, synthesizer=_stub_synth)
    manifest_p = calib_dir / "manifest.json"
    assert manifest_p.is_file()
    rows = json.loads(manifest_p.read_text(encoding="utf-8"))
    assert len(rows) == 62
    assert {r["lang"] for r in rows} == set(COHERE_SUPPORTED_LANGUAGES)
    for row in rows:
        wav_p = calib_dir / row["wav"]
        assert not Path(row["wav"]).is_absolute()
        assert row["split"] == "calib"
        assert row["sha256"] == hashlib.sha256(wav_p.read_bytes()).hexdigest()

    # Clean audit against built-in eval splits passes with zero overlaps and portable keys only.
    audit_ok = corpus_audit.audit_calibration_against_eval(calib_dir, check_builtin_eval=True)
    assert audit_ok["passed"] is True
    assert audit_ok["calib_clip_count"] == 62
    assert set(audit_ok["calib_languages"]) == set(COHERE_SUPPORTED_LANGUAGES)
    assert len(audit_ok["calib_clip_hashes"]) == 62
    assert audit_ok["wav_sha256_overlaps"] == []
    assert audit_ok["transcript_overlaps"] == []
    users_prefix = "/" + "Users" + "/"
    assert users_prefix not in json.dumps(audit_ok)

    # Inject a WAV SHA-256 collision into a synthetic eval dir and verify detection.
    eval_wav_dir = tmp_path / "eval_wav_dup"
    eval_wav_dir.mkdir()
    dup_wav = eval_wav_dir / "dup.wav"
    dup_wav.write_bytes((calib_dir / rows[0]["wav"]).read_bytes())
    (eval_wav_dir / "manifest.json").write_text(
        json.dumps([{"id": "dup_0", "wav": "dup.wav", "lang": "en", "ref": "unrelated sentence"}]),
        encoding="utf-8",
    )
    audit_wav_dup = corpus_audit.audit_calibration_against_eval(
        calib_dir, eval_dirs=(eval_wav_dir,), check_builtin_eval=False
    )
    assert audit_wav_dup["passed"] is False
    assert len(audit_wav_dup["wav_sha256_overlaps"]) == 1

    # Inject a non-Latin transcript collision (ja) with differing punctuation and verify detection.
    ja_row = next(r for r in rows if r["lang"] == "ja")
    eval_txt_dir = tmp_path / "eval_txt_dup"
    eval_txt_dir.mkdir()
    other_wav = eval_txt_dir / "other.wav"
    write_wav_f32(other_wav, np.full(4000, 0.05, dtype=np.float32))
    (eval_txt_dir / "manifest.json").write_text(
        json.dumps([{"id": "ja_dup", "wav": "other.wav", "lang": "ja", "ref": ja_row["text"].rstrip("。")}]),
        encoding="utf-8",
    )
    audit_txt_dup = corpus_audit.audit_calibration_against_eval(
        calib_dir, eval_dirs=(eval_txt_dir,), check_builtin_eval=False
    )
    assert audit_txt_dup["passed"] is False
    assert len(audit_txt_dup["transcript_overlaps"]) == 1
    assert audit_txt_dup["transcript_overlaps"][0]["calib_lang"] == "ja"

    # Calibration manifest using "language" key preserves lang tag; direct calib_clips list detects WAV dup.
    lang_alias_dir = tmp_path / "calib_lang_alias"
    lang_alias_dir.mkdir()
    alias_wav = lang_alias_dir / "alias.wav"
    alias_wav.write_bytes((calib_dir / rows[0]["wav"]).read_bytes())
    (lang_alias_dir / "manifest.json").write_text(
        json.dumps([{"id": "a0", "wav": "alias.wav", "language": "ES", "text": "hola mundo"}]),
        encoding="utf-8",
    )
    alias_audit = corpus_audit.audit_calibration_against_eval(
        lang_alias_dir, eval_dirs=(eval_wav_dir,), check_builtin_eval=False
    )
    assert alias_audit["calib_languages"] == ["es"]
    assert alias_audit["wav_sha256_eval_dirs_checked"] == ["eval_wav_dup"]
    assert alias_audit["passed"] is False

    direct_clip_audit = corpus_audit.audit_calibration_against_eval(
        (calib_dir / rows[0]["wav"],), eval_dirs=(eval_wav_dir,), check_builtin_eval=False
    )
    assert direct_clip_audit["passed"] is False
    assert len(direct_clip_audit["wav_sha256_overlaps"]) == 1


def test_exporter_gptq_report_fails_loud_on_leakage_and_surfaces_rtn(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import json

    import numpy as np

    from ane_weights import corpus_audit, gptq
    from ane_weights.cohere import exporter

    calib_dir = tmp_path / "calib_leak"
    gptq.generate_calibration_clips(
        calib_dir,
        num_clips=2,
        seed=7,
        synthesizer=lambda *_: np.linspace(-0.1, 0.1, 4000, dtype=np.float32),
    )
    # Fail-loud check: when audit_calibration_against_eval returns passed=False, exporter raises ValueError.
    monkeypatch.setattr(
        corpus_audit,
        "audit_calibration_against_eval",
        lambda *a, **kw: {
            "passed": False,
            "calib_clip_count": 2,
            "calib_languages": ["en"],
            "calib_clip_hashes": ["deadbeef"],
            "wav_sha256_overlaps": [{"calib_id": "calib_00"}],
            "transcript_overlaps": [],
        },
    )
    model_dir = tmp_path / "model"
    model_dir.mkdir()
    (model_dir / "config.json").write_text(json.dumps({}), encoding="utf-8")
    with pytest.raises(ValueError, match="leakage audit"):
        exporter.export_cohere_bundle(
            model_dir,
            tmp_path / "out",
            precision="q4",
            gptq_w4=True,
            calib_dir=calib_dir,
        )
