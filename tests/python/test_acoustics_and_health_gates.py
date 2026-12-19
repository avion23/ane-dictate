"""Unit tests for synthetic shoebox room acoustics, multi-condition GPTQ scheduling, and the 5 CI health gates."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest

from ane_weights import corpus_audit, gptq
from ane_weights.acoustics import (
    CONDITION_CYCLE,
    apply_condition,
    apply_condition_pair,
    apply_mems_mic_profile,
    cafe_babble_mix,
    condition_for_index,
    convolve_reverb,
    direct_path_sample,
    dish_clink_burst,
    eyring_reflection,
    measure_rt60,
    multi_condition_copies,
    multi_condition_pairs,
    random_boundary_crop,
    shoebox_rir,
)
from ane_weights.eval import health_gates as hg_mod
from ane_weights.eval.health_gates import (
    GATE_EN_CLAUSES,
    GATE_MULTILINGUAL_SENTENCES,
    GateThresholds,
    evaluate_gate_metrics,
)
from ane_weights.eval.quality import DICTATION_CLAUSES
from ane_weights.tts_corpus import TRAIN_PROMPTS
from ane_weights.types import RATE


def _voiced_clip(freq_hz: float, dur_s: float = 1.4, amp: float = 0.22) -> np.ndarray:
    t = np.arange(int(round(dur_s * RATE)), dtype=np.float64) / RATE
    env = np.ones_like(t)
    env[: int(0.08 * RATE)] = 0.0
    env[-int(0.08 * RATE) :] = 0.0
    sig = amp * env * (np.sin(2.0 * math.pi * freq_hz * t) + 0.35 * np.sin(4.0 * math.pi * freq_hz * t))
    return sig.astype(np.float32)


def test_shoebox_rir_geometry_reproducibility_and_rt60_monotonicity() -> None:
    room = (6.5, 5.2, 3.1)
    assert 0.0 < eyring_reflection(room, 0.30) < eyring_reflection(room, 0.70) < 1.0

    rir_a = shoebox_rir(np.random.default_rng(42), room, (2.0, 2.0, 1.4), (2.7, 2.4, 1.2), rt60_s=0.45)
    rir_b = shoebox_rir(np.random.default_rng(42), room, (2.0, 2.0, 1.4), (2.7, 2.4, 1.2), rt60_s=0.45)
    assert rir_a.dtype == np.float32
    assert np.array_equal(rir_a, rir_b)
    assert np.all(np.isfinite(rir_a))

    rir_dry = shoebox_rir(
        np.random.default_rng(7),
        room,
        (2.0, 2.0, 1.4),
        (2.7, 2.4, 1.2),
        rt60_s=0.30,
        max_order=12,
        position_jitter_m=0.0,
    )
    rir_wet = shoebox_rir(
        np.random.default_rng(7),
        room,
        (2.0, 2.0, 1.4),
        (2.7, 2.4, 1.2),
        rt60_s=0.70,
        max_order=12,
        position_jitter_m=0.0,
    )
    assert direct_path_sample(rir_dry) == direct_path_sample(rir_wet)
    assert measure_rt60(rir_dry) < measure_rt60(rir_wet)

    src = _voiced_clip(210.0, 0.6)
    wet = convolve_reverb(src, rir_dry)
    assert wet.shape == src.shape and wet.dtype == np.float32


def test_cafe_babble_mix_exact_snr_and_dish_clinks() -> None:
    rng = np.random.default_rng(99)
    clink = dish_clink_burst(rng)
    assert 240 <= clink.size <= 721
    assert math.isclose(float(np.max(np.abs(clink))), 1.0, rel_tol=1e-5)

    target = _voiced_clip(180.0, 1.6, amp=0.12)
    pool = [_voiced_clip(140.0 + 23.0 * k, 1.5, amp=0.10) for k in range(8)]
    for wanted_snr in (0.0, 5.0, 12.0):
        mix, rev_speech, scaled_noise = cafe_babble_mix(
            np.random.default_rng(100 + int(wanted_snr)),
            target,
            pool,
            snr_db=wanted_snr,
            n_talkers=8,
            clink_rate_hz=1.5,
            return_components=True,
        )
        assert mix.shape == target.shape and float(np.max(np.abs(mix))) <= 0.9801
        assert np.allclose(mix, rev_speech + scaled_noise, atol=1e-6)
        s_rms = float(np.sqrt(np.mean(rev_speech.astype(np.float64) ** 2)))
        n_rms = float(np.sqrt(np.mean(scaled_noise.astype(np.float64) ** 2)))
        got_snr = 20.0 * math.log10(s_rms / n_rms)
        assert math.isclose(got_snr, wanted_snr, abs_tol=1e-3)


def test_boundary_crops_and_multi_condition_copies() -> None:
    rng = np.random.default_rng(1234)
    clips = [_voiced_clip(160.0 + 17.0 * i, 1.5) for i in range(6)]
    cropped = random_boundary_crop(rng, clips[0], max_onset_ms=120, max_tail_ms=120)
    assert 0.5 * clips[0].size <= cropped.size <= clips[0].size

    copies = multi_condition_copies(rng, clips, stride=1)
    assert len(copies) == len(clips)
    assert all(c.dtype == np.float32 and np.all(np.isfinite(c)) and float(np.max(np.abs(c))) <= 0.9801 for c in copies)
    pairs = multi_condition_pairs(np.random.default_rng(1234), clips, stride=1)
    assert len(pairs) == len(clips)
    for student_c, teacher_c in pairs:
        assert student_c.shape == teacher_c.shape
        assert student_c.dtype == np.float32 and teacher_c.dtype == np.float32
        assert np.all(np.isfinite(student_c)) and np.all(np.isfinite(teacher_c))
    for idx in range(len(CONDITION_CYCLE) * 2):
        cond = condition_for_index(idx)
        s_out, t_out = apply_condition_pair(np.random.default_rng(50 + idx), clips[0], cond, clips[1:])
        single = apply_condition(np.random.default_rng(50 + idx), clips[0], cond, clips[1:])
        assert np.array_equal(s_out, single)
        assert s_out.dtype == np.float32 and s_out.size > 0 and s_out.shape == t_out.shape


def test_multilingual_gptq_schedule_disjoint_and_covers_six_languages() -> None:
    schedule = gptq.calibration_prompt_schedule(12)
    langs = {lang for lang, _, _, _ in schedule}
    assert langs == {"en", "de", "fr", "es", "it", "nl"}

    all_calib = {text.lower() for _, _, _, text in gptq.calibration_prompt_schedule()}
    forbidden = (
        {t.lower() for _, t in TRAIN_PROMPTS}
        | {t.lower() for _, t in DICTATION_CLAUSES}
        | {t.lower() for _, t in GATE_EN_CLAUSES}
        | {t.lower() for prompts in GATE_MULTILINGUAL_SENTENCES.values() for t in prompts}
    )
    assert all_calib.isdisjoint(forbidden)

    def _fake_synth(text: str, wav_path: Path, voice: str | None, rate: int) -> np.ndarray:
        return _voiced_clip(150.0 + (len(text) % 90) + (rate % 30), 1.2)

    synth_clips = gptq.generate_calibration_clips(num_clips=12, seed=77, synthesizer=_fake_synth)
    assert len(synth_clips) == 12
    assert all(c.dtype == np.float32 and np.all(np.isfinite(c)) for c in synth_clips)


def test_health_gates_evaluator_catches_each_failure_mode() -> None:
    clean_ok = {"en": 2.4, "de": 5.1, "es": 4.2, "it": 6.0}
    baseline = evaluate_gate_metrics(
        clean_wer_by_lang=clean_ok,
        cafe_live_wer_pct=11.5,
        cafe_blank_blackouts=0,
        multipiece_missing_clauses=0,
        nonspeech_words=0,
        batch_rtf=0.0052,
        sticky_inf_events=0,
    )
    assert baseline["passed"] is True
    assert all(g["passed"] for g in baseline["gates"])

    # Plant regressions in each of the 5 gates independently and verify exact gate failure
    cases = [
        ({"clean_wer_by_lang": {"en": 12.5, "de": 5.1}}, 0),
        ({"cafe_blank_blackouts": 1}, 1),
        ({"multipiece_missing_clauses": 1}, 2),
        ({"nonspeech_words": 2}, 3),
        ({"sticky_inf_events": 1}, 4),
    ]
    for override, expected_failed_idx in cases:
        kwargs = dict(
            clean_wer_by_lang=clean_ok,
            cafe_live_wer_pct=11.5,
            cafe_blank_blackouts=0,
            multipiece_missing_clauses=0,
            nonspeech_words=0,
            batch_rtf=0.0052,
            sticky_inf_events=0,
            thresholds=GateThresholds(),
        )
        kwargs.update(override)
        res = evaluate_gate_metrics(**kwargs)
        assert res["passed"] is False
        failed = [i for i, g in enumerate(res["gates"]) if not g["passed"]]
        assert failed == [expected_failed_idx]


def test_mems_mic_profile_and_retraining_quota_planner() -> None:
    rng = np.random.default_rng(99)
    t = np.arange(RATE, dtype=np.float32) / float(RATE)
    speech_like = (0.12 * np.sin(2.0 * np.pi * 220.0 * t) + 0.05 * np.sin(2.0 * np.pi * 4200.0 * t)).astype(np.float32)
    filtered = apply_mems_mic_profile(rng, speech_like)
    assert filtered.shape == speech_like.shape and filtered.dtype == np.float32
    assert np.all(np.isfinite(filtered)) and float(np.max(np.abs(filtered))) <= 0.981

    assert set(corpus_audit.RISING_DECLARATIVE_INTERROGATIVES.keys()) == {"en", "de", "fr", "es", "it", "nl"}
    plan_05 = corpus_audit.plan_retraining_benchmark_quotas(target_mde_pp=0.50)
    plan_10 = corpus_audit.plan_retraining_benchmark_quotas(target_mde_pp=1.00)
    assert plan_05["total_eval_clips"] >= 1000
    assert plan_05["total_eval_clips"] > 3 * plan_10["total_eval_clips"]
    assert plan_05["total_interrogative_clips"] >= int(0.18 * plan_05["total_eval_clips"])


def test_audit_coreml_bundle_mil_dispatches_cleanly_and_fails_loudly_when_missing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import argparse

    from ane_weights.eval import closed_loop, corpus, multilingual, quality

    # Missing CoreML bundle raises FileNotFoundError loudly (never silent 0); non-CoreML backends raise ValueError.
    empty = tmp_path / "empty_model"
    empty.mkdir()
    with pytest.raises(FileNotFoundError):
        hg_mod._audit_coreml_bundle_mil(empty, "cohere-coreml", "q4")
    with pytest.raises(FileNotFoundError):
        hg_mod._audit_coreml_bundle_mil(empty, "parakeet-coreml", "q4")
    with pytest.raises(ValueError, match="unsupported for backend"):
        hg_mod._audit_coreml_bundle_mil(empty, "cohere-cpu", "q4")
    with pytest.raises(ValueError, match="unsupported for backend"):
        hg_mod._audit_coreml_bundle_mil(empty, "whistle", "q4")

    # CoreML backends dispatch directly to ane_weights.mil_audit.audit_coreml_bundle_mil on coreml_<precision>
    # without crashing or fabricating sticky_inf_events=0.
    coreml_dir = empty / "coreml_q4"
    coreml_dir.mkdir()
    seen_bundle: list[Path] = []
    stub_audit = {
        "bundle_dir": str(coreml_dir),
        "models_audited": ["encoder_t112.mlmodelc"],
        "blob_records": 42,
        "sticky_inf_count": None,
        "sticky_inf_measured": False,
    }
    monkeypatch.setattr(
        hg_mod,
        "audit_coreml_bundle_mil",
        lambda bdir: seen_bundle.append(Path(bdir)) or stub_audit,
    )
    res_cohere = hg_mod._audit_coreml_bundle_mil(empty, "cohere-coreml", "q4")
    res_pk = hg_mod._audit_coreml_bundle_mil(empty, "parakeet-coreml", "q4")
    assert res_cohere["sticky_inf_count"] is None and res_cohere["blob_records"] == 42
    assert res_pk["models_audited"] == ["encoder_t112.mlmodelc"]
    assert seen_bundle == [coreml_dir, coreml_dir]

    # Gate 5 accepts static mil_audit cleanly while keeping sticky_inf_events=None, and rejects empty mil_audit.
    ok_g5 = evaluate_gate_metrics(
        clean_wer_by_lang={"en": 2.0},
        cafe_live_wer_pct=10.0,
        cafe_blank_blackouts=0,
        multipiece_missing_clauses=0,
        nonspeech_words=0,
        batch_rtf=0.005,
        sticky_inf_events=None,
        mil_audit=stub_audit,
    )
    assert ok_g5["passed"] is True
    assert ok_g5["gates"][4]["metrics"]["sticky_inf_events"] is None
    assert ok_g5["gates"][4]["metrics"]["mil_audit_blob_records"] == 42

    bad_g5 = evaluate_gate_metrics(
        clean_wer_by_lang={"en": 2.0},
        cafe_live_wer_pct=10.0,
        cafe_blank_blackouts=0,
        multipiece_missing_clauses=0,
        nonspeech_words=0,
        batch_rtf=0.005,
        sticky_inf_events=None,
        mil_audit={"models_audited": [], "blob_records": 0},
    )
    assert bad_g5["passed"] is False and bad_g5["gates"][4]["passed"] is False

    # Tier-1 Cohere CLI defaults across eval/ modules.
    ap_ml = argparse.ArgumentParser()
    multilingual.add_multilingual_arguments(ap_ml)
    ml_args = ap_ml.parse_args([])
    assert ml_args.backend == "cohere-coreml"
    assert ap_ml.parse_args(["--backend", "cohere-coreml"]).backend == "cohere-coreml"

    ap_q = argparse.ArgumentParser()
    quality.add_quality_arguments(ap_q)
    assert all(cfg.startswith("cohere-coreml:") for cfg in ap_q.parse_args([]).configs)

    ap_cl = argparse.ArgumentParser()
    closed_loop.add_closed_loop_arguments(ap_cl)
    assert all(cfg.startswith("cohere-coreml:") for cfg in ap_cl.parse_args([]).configs)

    ap_corp = argparse.ArgumentParser()
    corpus.add_corpus_arguments(ap_corp)
    assert ap_corp.parse_args([]).backend == "cohere-coreml"

    ap_hg = argparse.ArgumentParser()
    hg_mod.add_health_gates_arguments(ap_hg)
    hg_args = ap_hg.parse_args(["--audit-mil"])
    assert hg_args.backend == "cohere-coreml" and hg_args.audit_mil is True


def test_loop_crossfade_suppresses_wrap_click_and_condition_pair_scales_jointly() -> None:
    from ane_weights.acoustics import AcousticCondition, _loop_with_crossfade

    # Sawtooth-like clip has a huge discontinuity (-0.8 -> +0.8) if wrapped hard.
    clip = np.linspace(-0.8, 0.8, 1600, dtype=np.float32)
    hard = np.resize(np.roll(clip, -800), 3200)
    smooth = _loop_with_crossfade(clip, 800, 3200, xfade=240)
    assert smooth.shape == (3200,)
    assert float(np.max(np.abs(np.diff(hard)))) > 1.5
    assert float(np.max(np.abs(np.diff(smooth)))) < 0.05

    # Loud clip exceeding 0.98 is scaled jointly (zero flat-top hard clipping, ratio preserved).
    t = np.arange(8000, dtype=np.float32) / float(RATE)
    loud = (1.5 * np.sin(2.0 * math.pi * 220.0 * t)).astype(np.float32)
    student, teacher = apply_condition_pair(
        np.random.default_rng(7), loud, AcousticCondition.BOUNDARY_CROP, ()
    )
    assert float(np.max(np.abs(student))) <= 0.98 + 1e-6
    assert float(np.max(np.abs(teacher))) <= 0.98 + 1e-6
    # Student and teacher remain proportional with sine crest factor sqrt(2) (no hard-clip flat-topping).
    assert np.allclose(student, teacher, atol=1e-6)
    rms_s = float(np.sqrt(np.mean(np.square(student, dtype=np.float64))))
    crest = float(np.max(np.abs(student))) / rms_s
    assert crest == pytest.approx(math.sqrt(2.0), rel=0.02)
