"""Executable eternal-law regression tests covering statistical gates, BCa ties, ASR metrics, MIL audit & GPTQ."""

from __future__ import annotations

import importlib.util
import json
import re
import struct
import subprocess
from pathlib import Path

import numpy as np
import pytest
from safetensors.numpy import load_file, save_file

from ane_weights import asr_metrics as am
from ane_weights import statistics as st
from ane_weights.cohere.healing import solve_moment_gptq_w4, teacher_student_kl_loss
from ane_weights.cohere.pipeline import run_quality_and_bench_gates, verify_cohere_bundle
from ane_weights.cohere.spec import CohereConfig, top1_singular_energy_ratio
from ane_weights.eval import compare as eval_compare
from ane_weights.eval import health_gates as hg_mod
from ane_weights.eval import quality as eval_quality
from ane_weights.gptq import centered_covariance, cholesky_hessian_inv_upper, weighted_kmeans_1d_fp16
from ane_weights.mil_audit import audit_coreml_bundle_mil

REPO_ROOT = Path(__file__).resolve().parents[2]


def _load_cohere_exporter():
    from ane_weights.cohere import exporter

    return exporter


def _load_pipeline_test_module():
    path = Path(__file__).resolve().parent / "test_cohere_pipeline.py"
    spec = importlib.util.spec_from_file_location("test_cohere_pipeline_eternal_helper", path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


# --- 1. Statistical primitives: BCa exact ties, NI duality, p90 inverted_cdf, cluster resampling & calibration ---


def test_bca_exact_rational_ties_and_non_inferiority_duality() -> None:
    r1 = st.paired_ratio_bootstrap([1, 1], [103, 103], [2, 1], [103, 103], n_resamples=2000, seed=20261218)
    assert r1["ci_bca"] == pytest.approx([0.0, 100.0 / 103.0], rel=0.0, abs=1e-12)
    ni1 = st.tost_non_inferiority(r1, margin=0.50, higher_is_better=False, alpha=0.05)
    assert ni1["passed"] is False and ni1["method"] == "bca"

    for alpha in (0.01, 0.05, 0.10):
        for margin in (0.40, 0.50, 0.80, 1.10):
            res = st.tost_non_inferiority(r1, margin=margin, higher_is_better=False, alpha=alpha)
            assert res["passed"] == (res["confidence_bound"] < margin)
            assert res["passed"] == (res["p_non_inferior"] < alpha)

    r2 = st.paired_ratio_bootstrap([1, 1], [3, 3], [0, 1], [3, 3], n_resamples=2000, seed=20261208)
    assert r2["ci_bca"] == pytest.approx([-100.0 / 3.0, 0.0], rel=0.0, abs=1e-12)
    assert r2["p_value"] == pytest.approx(1.0)

    r_single = st.paired_ratio_bootstrap([0], [1], [0], [1], n_resamples=200)
    assert r_single["inference_available"] is False
    ni_single = st.tost_non_inferiority(r_single, margin=0.50)
    assert ni_single["passed"] is False and ni_single["method"] == "unavailable"

    r_loo_bad = st.paired_ratio_bootstrap([0, 1], [0, 1], [1, 0], [1, 0], n_resamples=400)
    assert r_loo_bad["inference_available"] is False
    assert r_loo_bad["ci_bca"] == [None, None]
    assert st.tost_non_inferiority(r_loo_bad, margin=0.50)["passed"] is False


def test_paired_latency_p90_inverted_cdf_and_cluster_permutation() -> None:
    r = st.paired_latency_test([[0] * 10], [[0] * 9 + [100]], n_resamples=200)
    p90 = r["p90_ms"]
    assert p90["delta"] == 0.0
    assert p90["ci_percentile"] == [0.0, 0.0]
    assert p90["inference_available"] is False
    assert st.tost_non_inferiority(p90, margin=5.0, higher_is_better=False)["passed"] is False

    lags_a = [[100.0] * 5 + [200.0] * 5 for _ in range(4)]
    lags_b = [[105.0] * 5 + [240.0] * 5 for _ in range(4)]
    res = st.paired_latency_test(lags_a, lags_b, n_resamples=500, seed=17)
    assert res["p90_ms"]["inference_available"] is True
    assert res["p90_ms"]["ci_percentile"][0] <= res["p90_ms"]["delta"] <= res["p90_ms"]["ci_percentile"][1]
    assert res["p90_ms"]["sign_flip_exact"] is True


def test_cluster_ids_replication_invariance_ratio_and_sign_flip() -> None:
    na = np.array([0.0, 1.0, 0.0, 2.0, 1.0, 0.0], dtype=np.float64)
    da = np.array([10.0, 12.0, 8.0, 15.0, 10.0, 9.0], dtype=np.float64)
    nb = np.array([0.0, 2.0, 1.0, 3.0, 1.0, 1.0], dtype=np.float64)
    cids = ["s0", "s1", "s2", "s3", "s4", "s5"]

    base_boot = st.paired_ratio_bootstrap(na, da, nb, da, cluster_ids=cids, n_resamples=1000, seed=99)
    rep_boot = st.paired_ratio_bootstrap(
        np.repeat(na, 5), np.repeat(da, 5), np.repeat(nb, 5), np.repeat(da, 5),
        cluster_ids=np.repeat(cids, 5).tolist(),
        n_resamples=1000,
        seed=99,
    )
    assert rep_boot["independent_clusters"] == base_boot["independent_clusters"] == 6
    assert rep_boot["delta"] == pytest.approx(base_boot["delta"])
    assert rep_boot["se"] == pytest.approx(base_boot["se"])
    assert rep_boot["ci_bca"] == pytest.approx(base_boot["ci_bca"])
    assert rep_boot["p_value"] == pytest.approx(base_boot["p_value"])

    diffs = nb - na
    base_sf = st.paired_sign_flip_test(diffs, cluster_ids=cids)
    rep_sf = st.paired_sign_flip_test(np.repeat(diffs, 5), cluster_ids=np.repeat(cids, 5).tolist())
    assert rep_sf["independent_clusters"] == 6
    assert rep_sf["p_value"] == pytest.approx(base_sf["p_value"])

    mde_1 = st.minimum_detectable_effect(na, da, nb, da, cluster_ids=cids)
    mde_5 = st.minimum_detectable_effect(
        np.repeat(na, 5), np.repeat(da, 5), np.repeat(nb, 5), np.repeat(da, 5),
        cluster_ids=np.repeat(cids, 5).tolist(),
    )
    assert mde_5["mde"] == pytest.approx(mde_1["mde"])
    assert mde_5["se"] == pytest.approx(mde_1["se"])


def test_calibration_aurc_ties_and_threshold_replay_safety() -> None:
    confs_const = [0.5] * 50
    hits_1 = [True] * 25 + [False] * 25
    hits_2 = [False] * 25 + [True] * 25
    cal_1 = st.calibration_diagnostics(confs_const, hits_1)
    cal_2 = st.calibration_diagnostics(confs_const, hits_2)
    assert cal_1["aurc"] == pytest.approx(0.5, abs=1e-5)
    assert cal_2["aurc"] == pytest.approx(0.5, abs=1e-5)

    c = np.array([0.90004] * 60 + [0.90001] * 40)
    ok = np.array([True] * 60 + [False] * 40)
    cal = st.calibration_diagnostics(c, ok, target_risk=0.02)
    tau = cal["recommended_fast_confidence"]
    if tau is not None:
        chosen = c >= tau
        assert float(np.mean(~ok[chosen])) <= 0.02


def test_large_corpus_mcnemar_and_sign_test_never_overflow() -> None:
    assert am.sign_test_p_value(600, 600) == pytest.approx(1.0)
    assert am.sign_test_p_value(600, 500) < 0.01

    mc = st.exact_mcnemar_test([False, True] * 600, [True, False] * 600)
    assert mc["exact_p_value"] == pytest.approx(1.0)
    assert 0.0 <= mc["mid_p_value"] <= 1.0


# --- 2. ASR metrics, Unicode normalization, rescoring parity & compare gates ---


def test_lang_vs_language_rescore_parity_and_quality_propagation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    row_in = {"wav": "/t/d.wav", "text": "Das ist gut.", "eval_count": 1, "encoder_ms": 5.0, "total_ms": 8.0,
              "audio_s": 1.0, "duty_pct": 0.5}
    s_lang = am.score_row({"category": "de", "wav": "/t/d.wav", "ref": "Das ist gut, 250 €.", "lang": "de"}, row_in)
    s_language = am.score_row(
        {"category": "de", "wav": "/t/d.wav", "ref": "Das ist gut, 250 €.", "language": "de"}, row_in
    )
    assert s_lang["norm_wer_pct"] == s_language["norm_wer_pct"]
    assert s_lang["language"] == s_language["language"] == "de"

    re_lang = eval_compare.refresh_item_metrics(s_lang)
    re_language = eval_compare.refresh_item_metrics(s_language)
    assert re_lang["norm_wer_pct"] == re_language["norm_wer_pct"]
    assert (
        eval_quality._rescored([s_lang])[0]["norm_wer_pct"]
        == eval_quality._rescored([s_language])[0]["norm_wer_pct"]
    )

    # Mock `synthesize_say` + `human_entries` to verify language propagation onto noise/reverb/SNR derivatives.
    synth_wav = tmp_path / "src.wav"
    audio_samples = np.full(16000, 0.1, dtype=np.float32)
    monkeypatch.setattr(eval_quality, "synthesize_say", lambda _txt, _p, _v: audio_samples)
    monkeypatch.setattr(eval_quality, "trim_edges", lambda x: x)
    monkeypatch.setattr(
        eval_quality,
        "human_entries",
        lambda _h: [({"id": "h0", "wav": str(synth_wav), "ref": "Hallo Welt.", "language": "de"}, synth_wav)],
    )
    monkeypatch.setattr(eval_quality, "read_wav_f32", lambda _p: audio_samples)
    suite = eval_quality.build_suite(tmp_path / "suite", tmp_path, snr_sweep=True)
    derived_human = [
        it
        for it in suite
        if it["category"] in ("noisy_snr12_dc", "reverb_rt60_450ms", "snr_m5db") and it["name"] == "h0"
    ]
    assert len(derived_human) == 3
    assert all(it.get("language") == "de" for it in derived_human)


def test_unicode_cjk_arabic_nfd_and_mixed_empty_ref_summarize() -> None:
    assert am.normalize_open_asr_words("が ぱ カ\u3099 ﾊ\u309a", language="ja") == ["が", "ぱ", "ガ", "パ"]
    assert am.normalize_asr_words("عَلَم عَلَمٌ", language="ar") == ["عَلَم", "عَلَمٌ"]
    assert am.normalize_words("عَلَم") == ["عَلَم"]
    assert (
        am.normalize_asr_words("e\u0301cole", language="fr")
        == am.normalize_asr_words("école", language="fr")
        == ["école"]
    )

    # Mixed speech and empty-ref utterances in one category isolate WER from non-speech hallucinations cleanly.
    rows = [
        am.score_row(
            {"category": "mixed", "wav": "/t/1.wav", "ref": "hello world"},
            {
                "wav": "/t/1.wav",
                "text": "hello world",
                "eval_count": 1,
                "encoder_ms": 5.0,
                "total_ms": 6.0,
                "audio_s": 1.0,
                "duty_pct": 0.5,
            },
        ),
        am.score_row(
            {"category": "mixed", "wav": "/t/2.wav", "ref": ""},
            {
                "wav": "/t/2.wav",
                "text": "uh phantom words",
                "eval_count": 1,
                "encoder_ms": 5.0,
                "total_ms": 6.0,
                "audio_s": 1.0,
                "duty_pct": 0.5,
            },
        ),
    ]
    summary = am.summarize(rows)
    assert summary["normalized_speech_wer_pct"] == 0.0
    assert summary["nonspeech_hallucinated_words"] == 3

    assert hg_mod._word_error_pct([""], ["hallucination"]) is None
    assert (
        hg_mod.evaluate_gate_metrics(
            clean_wer_by_lang={"en": None},
            cafe_live_wer_pct=1.0,
            cafe_blank_blackouts=0,
            multipiece_missing_clauses=0,
            nonspeech_words=0,
            batch_rtf=0.1,
            sticky_inf_events=None,
        )["passed"]
        is False
    )
    assert (
        hg_mod.evaluate_gate_metrics(
            clean_wer_by_lang={"en": 1.0},
            cafe_live_wer_pct=None,
            cafe_blank_blackouts=0,
            multipiece_missing_clauses=0,
            nonspeech_words=0,
            batch_rtf=0.1,
            sticky_inf_events=None,
        )["passed"]
        is False
    )


def test_eval_compare_eternal_laws_missing_metrics_protected_slices_and_symmetry() -> None:
    # 1. Missing candidate latency flips PASS -> FAIL.
    base_lat = [
        {"id": str(i), "category": "clean", "ref": "a", "hyp": "a", "commit_lags_ms": [20.0]} for i in range(20)
    ]
    cand_drop = [{**r, "commit_lags_ms": []} for r in base_lat]
    rep_drop = eval_compare.compare_scored_items(base_lat, cand_drop, n_resamples=400)
    assert rep_drop["gate"]["passed"] is False
    assert rep_drop["gate"]["latency_measurements_complete"] is False

    # 1b. Tail latency (p90_ms) regression alone fails gate while mean lag delta stays within mean margin.
    base_tail = [
        {"id": str(i), "category": "clean", "ref": "a", "hyp": "a", "commit_lags_ms": [10.0] * 8 + [15.0] * 2}
        for i in range(10)
    ]
    cand_tail = [
        {"id": str(i), "category": "clean", "ref": "a", "hyp": "a", "commit_lags_ms": [10.0] * 8 + [120.0] * 2}
        for i in range(10)
    ]
    rep_tail = eval_compare.compare_scored_items(
        base_tail, cand_tail, max_lag_margin_ms=25.0, n_resamples=400
    )
    assert rep_tail["gate"]["mean_lag_non_inferiority"]["passed"] is True
    assert rep_tail["gate"]["p90_lag_non_inferiority"]["passed"] is False
    assert rep_tail["gate"]["passed"] is False

    # 2. Protected severe-noise slice regression (N=1) blocks overall gate even if clean improves 100% -> 0%.
    clean_a = [{"id": f"c{i}", "category": "clean", "ref": "a", "hyp": "b"} for i in range(19)]
    clean_b = [{"id": f"c{i}", "category": "clean", "ref": "a", "hyp": "a"} for i in range(19)]
    sev_a = [{"id": "s0", "category": "snr_m5db", "ref": "a", "hyp": "a"}]
    sev_b = [{"id": "s0", "category": "snr_m5db", "ref": "a", "hyp": "b"}]
    rep_prot = eval_compare.compare_scored_items(clean_a + sev_a, clean_b + sev_b, n_resamples=400)
    assert rep_prot["gate"]["passed"] is False
    assert rep_prot["gate"]["protected_slices_ok"] is False
    assert any("regressed" in reason for reason in rep_prot["gate"]["failure_reasons"])

    # 2b. Underpowered protected slice with non-positive delta (delta <= 0) warns as uncertified
    # instead of falsely rejecting the candidate.
    under_a = [
        {"id": "u0", "category": "snr_m5db", "ref": "one two three four", "hyp": "one two bad bad"},
        {"id": "u1", "category": "snr_m5db", "ref": "one two three four", "hyp": "one two three four"},
        {"id": "u2", "category": "snr_m5db", "ref": "one two three four", "hyp": "one two three bad"},
    ]
    under_b = [
        {"id": "u0", "category": "snr_m5db", "ref": "one two three four", "hyp": "one two three four"},
        {"id": "u1", "category": "snr_m5db", "ref": "one two three four", "hyp": "one two three bad"},
        {"id": "u2", "category": "snr_m5db", "ref": "one two three four", "hyp": "one two three bad"},
    ]
    rep_under = eval_compare.compare_scored_items(under_a, under_b, max_norm_wer_margin_pct=0.50, n_resamples=400)
    assert rep_under["metrics"]["norm_wer_pct"]["delta"] < 0.0
    assert rep_under["gate"]["protected_slices_ok"] is True
    assert "snr_m5db" not in rep_under["gate"]["protected_slices"]
    assert rep_under["gate"]["protected_slices"]["severe_noise"]["underpowered_uncertified"] is True
    assert any("underpowered/uncertified" in w for w in rep_under["gate"]["warnings"])
    assert not any("regressed" in r for r in rep_under["gate"]["failure_reasons"])

    # 3. Missing candidate calibration ECE, ECE regression, or punct regression fails gate.
    confs_a = [
        {
            "id": f"k{i}",
            "category": "clean",
            "ref": "hello, world?",
            "hyp": "hello, world?",
            "scored_word_confs": [0.98, 0.98],
            "scored_word_hits": [True, True],
        }
        for i in range(6)
    ]
    confs_b_no_cal = [{k: v for k, v in r.items() if not k.startswith("scored_word_")} for r in confs_a]
    assert eval_compare.compare_scored_items(confs_a, confs_b_no_cal, n_resamples=300)["gate"]["passed"] is False
    confs_b_bad_ece = [{**r, "scored_word_confs": [0.55, 0.55]} for r in confs_a]
    rep_bad_ece = eval_compare.compare_scored_items(confs_a, confs_b_bad_ece, n_resamples=300)
    assert rep_bad_ece["gate"]["ece_gate"]["passed"] is False and rep_bad_ece["gate"]["passed"] is False
    confs_b_no_punct = [{**r, "hyp": "hello world"} for r in confs_a]
    rep_no_punct = eval_compare.compare_scored_items(
        confs_a, confs_b_no_punct, max_norm_wer_margin_pct=5.0, n_resamples=300
    )
    assert rep_no_punct["gate"]["aligned_punct_f1_non_inferiority"]["passed"] is False
    assert rep_no_punct["gate"]["passed"] is False

    # 4. Pure non-speech comparisons execute cleanly without crashing.
    ns_rep = eval_compare.compare_scored_items(
        [{"id": "n0", "category": "nonspeech_disturbances", "ref": "", "hyp": ""}],
        [{"id": "n0", "category": "nonspeech_disturbances", "ref": "", "hyp": ""}],
        n_resamples=200,
    )
    assert ns_rep["gate"]["passed"] is False
    assert "Gate: FAIL" in eval_compare.format_comparison_markdown(ns_rep)

    # 5. Row-shuffled canonical sorting guarantees exact anti-symmetry CI(A-B) == -CI(B-A).
    pair_a = [
        {
            "id": f"x{i}",
            "category": "clean",
            "ref": "one two three",
            "hyp": "one two four" if i % 3 == 0 else "one two three",
        }
        for i in range(10)
    ]
    pair_b = [
        {
            "id": f"x{i}",
            "category": "clean",
            "ref": "one two three",
            "hyp": "one nine four" if i % 4 == 0 else "one two three",
        }
        for i in range(10)
    ]
    ab = eval_compare.compare_scored_items(pair_a, pair_b, n_resamples=500, seed=777)
    ba = eval_compare.compare_scored_items(list(reversed(pair_b)), list(reversed(pair_a)), n_resamples=500, seed=777)
    assert ab["metrics"]["norm_wer_pct"]["delta"] == pytest.approx(-ba["metrics"]["norm_wer_pct"]["delta"], abs=1e-12)
    assert ab["metrics"]["norm_wer_pct"]["ci_bca"] == pytest.approx(
        [-ba["metrics"]["norm_wer_pct"]["ci_bca"][1], -ba["metrics"]["norm_wer_pct"]["ci_bca"][0]], abs=1e-12
    )

    # 6. Rejects mismatched ref text (same word count), language mismatch, audio hash mismatch, and missing clip id.
    with pytest.raises(ValueError, match="Reference text mismatch"):
        eval_compare.compare_scored_items(
            [{"id": "1", "category": "c", "ref": "one two", "hyp": "one two"}],
            [{"id": "1", "category": "c", "ref": "one three", "hyp": "one three"}],
            n_resamples=200,
        )
    with pytest.raises(ValueError, match="Language mismatch"):
        eval_compare.compare_scored_items(
            [{"id": "1", "category": "c", "language": "de", "ref": "hallo", "hyp": "hallo"}],
            [{"id": "1", "category": "c", "language": "fr", "ref": "hallo", "hyp": "hallo"}],
            n_resamples=200,
        )
    with pytest.raises(ValueError, match="Audio hash mismatch"):
        eval_compare.compare_scored_items(
            [{"id": "1", "category": "c", "wav_sha256": "aaa", "ref": "hi", "hyp": "hi"}],
            [{"id": "1", "category": "c", "wav_sha256": "bbb", "ref": "hi", "hyp": "hi"}],
            n_resamples=200,
        )
    with pytest.raises(ValueError, match="missing clip identifier"):
        eval_compare.compare_scored_items([{"ref": "hi", "hyp": "hi"}], [{"ref": "hi", "hyp": "hi"}], n_resamples=200)

    # 7. Single adjacent-duplicate (+1) warns without failing; large regression fails the gate.
    stutter_base = [
        {"id": f"st{i}", "category": "clean", "ref": "one two three four", "hyp": "one two three four"}
        for i in range(6)
    ]
    stutter_minor = [
        {**r, "hyp": "one two two three four"} if i == 0 else dict(r) for i, r in enumerate(stutter_base)
    ]
    rep_minor = eval_compare.compare_scored_items(
        stutter_base, stutter_minor, max_norm_wer_margin_pct=20.0, n_resamples=300
    )
    assert rep_minor["gate"]["adjacent_duplicates_no_regression"]["passed"] is True
    assert rep_minor["gate"]["adjacent_duplicates_no_regression"]["candidate"] == 1
    assert any("adjacent_duplicates +1" in w for w in rep_minor["gate"]["warnings"])

    stutter_cand = [
        {**r, "hyp": "one two two three four"} if i < 4 else dict(r) for i, r in enumerate(stutter_base)
    ]
    rep_stutter = eval_compare.compare_scored_items(
        stutter_base, stutter_cand, max_norm_wer_margin_pct=45.0, n_resamples=300
    )
    assert rep_stutter["gate"]["norm_wer_non_inferiority"]["passed"] is True
    assert rep_stutter["gate"]["adjacent_duplicates_no_regression"]["passed"] is False
    assert rep_stutter["gate"]["adjacent_duplicates_no_regression"]["candidate"] == 4
    assert rep_stutter["gate"]["passed"] is False
    assert any("adjacent_duplicates" in reason for reason in rep_stutter["gate"]["failure_reasons"])

    # 8. Single leaked filler (+1) warns without failing; large regression fails the gate.
    filler_minor = [
        {**r, "hyp": "one um two three four"} if i == 0 else dict(r) for i, r in enumerate(stutter_base)
    ]
    rep_f_minor = eval_compare.compare_scored_items(
        stutter_base, filler_minor, max_norm_wer_margin_pct=20.0, n_resamples=300
    )
    assert rep_f_minor["gate"]["leaked_fillers_no_regression"]["passed"] is True
    assert any("leaked_fillers +1" in w for w in rep_f_minor["gate"]["warnings"])

    filler_cand = [
        {**r, "hyp": "one um two three four"} if i < 4 else dict(r) for i, r in enumerate(stutter_base)
    ]
    rep_filler = eval_compare.compare_scored_items(
        stutter_base, filler_cand, max_norm_wer_margin_pct=45.0, n_resamples=300
    )
    assert rep_filler["gate"]["norm_wer_non_inferiority"]["passed"] is True
    assert rep_filler["gate"]["leaked_fillers_no_regression"]["passed"] is False
    assert rep_filler["gate"]["leaked_fillers_no_regression"]["candidate"] == 4
    assert rep_filler["gate"]["passed"] is False
    assert any("leaked_fillers" in reason for reason in rep_filler["gate"]["failure_reasons"])

    # 9. open_asr_wer_pct TOST regression fails the gate even when norm_wer_pct stays identical (delta == 0).
    #    German ß->ss is 1 error in diacritic-preserving norm_wer_pct but 0 errors in open_asr_wer_pct.
    oasr_base = [
        {
            "id": f"oa{i}",
            "category": "clean",
            "language": "de",
            "ref": "Die Straße ist lang",
            "hyp": "Die Strasse ist lang",
        }
        for i in range(6)
    ]
    oasr_cand = [
        {
            "id": f"oa{i}",
            "category": "clean",
            "language": "de",
            "ref": "Die Straße ist lang",
            "hyp": "Die Straße ist kurz",
        }
        for i in range(6)
    ]
    rep_oasr = eval_compare.compare_scored_items(oasr_base, oasr_cand, max_norm_wer_margin_pct=0.50, n_resamples=300)
    assert rep_oasr["metrics"]["norm_wer_pct"]["delta"] == pytest.approx(0.0, abs=1e-12)
    assert rep_oasr["gate"]["norm_wer_non_inferiority"]["passed"] is True
    assert rep_oasr["metrics"]["open_asr_wer_pct"]["delta"] > 10.0
    assert rep_oasr["gate"]["open_asr_wer_non_inferiority"]["passed"] is False
    assert rep_oasr["gate"]["passed"] is False
    assert any("open_asr_wer_non_inferiority" in reason for reason in rep_oasr["gate"]["failure_reasons"])

    # 10. Multilingual dataset protects `language:en` so English cannot regress behind non-English gains.
    multi_a = [
        *[
            {
                "id": f"de{i}",
                "category": "speech",
                "language": "de",
                "ref": "das haus ist groß",
                "hyp": "falsch falsch falsch falsch",
            }
            for i in range(10)
        ],
        *[
            {
                "id": f"en{i}",
                "category": "speech",
                "language": "en",
                "ref": "hello world today",
                "hyp": "hello world today",
            }
            for i in range(4)
        ],
    ]
    multi_b = [
        *[
            {
                "id": f"de{i}",
                "category": "speech",
                "language": "de",
                "ref": "das haus ist groß",
                "hyp": "das haus ist groß",
            }
            for i in range(10)
        ],
        *[
            {
                "id": f"en{i}",
                "category": "speech",
                "language": "en",
                "ref": "hello world today",
                "hyp": "hello wrong today",
            }
            for i in range(4)
        ],
    ]
    rep_multi = eval_compare.compare_scored_items(multi_a, multi_b, n_resamples=400)
    assert rep_multi["metrics"]["norm_wer_pct"]["delta"] < -20.0
    assert "language:en" in rep_multi["gate"]["protected_slices"]
    assert rep_multi["gate"]["protected_slices"]["language:en"]["passed"] is False
    assert rep_multi["gate"]["protected_slices_ok"] is False
    assert rep_multi["gate"]["passed"] is False

    # Monolingual English suite does not duplicate an unnecessary `language:en` protected slice.
    mono_en = eval_compare.compare_scored_items(stutter_base, stutter_base, n_resamples=200)
    assert "language:en" not in mono_en["gate"]["protected_slices"]
    assert mono_en["gate"]["passed"] is True


# --- 3. MIL audit, Matrix8 bounds, SwiGLU gauge enforcement, GPTQ PSD & Q8 parity ---


def test_mil_audit_matrix8_swiglu_gauge_and_bundle_verify_fail_closed(tmp_path: Path) -> None:
    pt = _load_pipeline_test_module()
    b_ok = pt._make_synthetic_cohere_bundle(tmp_path / "ok_bundle", precision="q4", buckets=(16,))

    # 1. Static MIL auditor reports sticky_inf_count=None (unmeasured), not false 0.
    static_audit = audit_coreml_bundle_mil(b_ok)
    assert static_audit["sticky_inf_count"] is None
    assert static_audit["sticky_inf_measured"] is False

    # 2. Ungauged bundle fails by default unless allow_legacy_ungauged=True.
    b_ungauged = pt._make_synthetic_cohere_bundle(
        tmp_path / "ungauged_bundle", precision="q4", buckets=(16,), omit_swiglu_gauge=True
    )
    with pytest.raises(ValueError, match="missing input gauge"):
        verify_cohere_bundle(b_ungauged, verify_sha256=False)
    assert verify_cohere_bundle(b_ungauged, allow_legacy_ungauged=True, verify_sha256=False)["passed"] is True

    # 3. NaN epsilon fails both `verify_cohere_bundle` and `audit_coreml_bundle_mil`.
    mil_p = b_ok / "encoder_t16.mlmodelc" / "model.mil"
    orig_mil = mil_p.read_text(encoding="utf-8")
    nan_mil = re.sub(r"val = fp16\([^)]+\)\];", "val = fp16(nan)];", orig_mil, count=1)
    mil_p.write_text(nan_mil, encoding="utf-8")
    with pytest.raises(ValueError, match="non-finite"):
        verify_cohere_bundle(b_ok, verify_sha256=False)
    with pytest.raises(ValueError, match="non-finite"):
        audit_coreml_bundle_mil(b_ok)
    mil_p.write_text(orig_mil, encoding="utf-8")

    # 4. Gamma BLOBFILE pointing to INT8 record (dtype mismatch) fails loudly.
    b_q8 = pt._make_synthetic_cohere_bundle(tmp_path / "q8_mismatch_bundle", precision="q8", buckets=(16,))
    q8_mil_p = b_q8 / "encoder_t16.mlmodelc" / "model.mil"
    q8_orig_mil = q8_mil_p.read_text(encoding="utf-8")
    m_i8 = re.search(
        r"data = tensor<int8, \[16, 16, 1, 1\]>\(BLOBFILE\(.*?offset = uint64\((\d+)\)\)",
        q8_orig_mil,
    )
    assert m_i8 is not None
    i8_off = m_i8.group(1)
    m_g = re.sub(
        r"(l0_n1_g = const\(\).*?offset = uint64\()\d+",
        rf"\g<1>{i8_off}",
        q8_orig_mil,
        count=1,
    )
    assert m_g != q8_orig_mil
    q8_mil_p.write_text(m_g, encoding="utf-8")
    with pytest.raises(ValueError, match="record dtype"):
        verify_cohere_bundle(b_q8, verify_sha256=False)
    with pytest.raises(ValueError, match="record dtype"):
        audit_coreml_bundle_mil(b_q8)

    # 5. Matrix8 negative scale, forbidden int8(-128), and nonzero weight under zero scale fail loudly.
    head_path = b_ok / "cpu_head.safetensors"
    with open(head_path, "rb") as f:
        hdr_len = struct.unpack("<Q", f.read(8))[0]
        raw_hdr = json.loads(f.read(hdr_len).decode("utf-8"))
        meta = raw_hdr.get("__metadata__")
    orig_tensors = load_file(str(head_path))
    neg_tensors = dict(orig_tensors)
    neg_scale = neg_tensors["dec.0.ffn.down.scale"].copy()
    neg_scale[0] = -1.0
    neg_tensors["dec.0.ffn.down.scale"] = neg_scale
    save_file(neg_tensors, str(head_path), metadata=meta)
    with pytest.raises(ValueError, match="negative scale"):
        verify_cohere_bundle(b_ok, verify_sha256=False)

    i128_tensors = dict(orig_tensors)
    bad_q = i128_tensors["dec.0.ffn.down.q"].copy()
    bad_q[0, 0] = -128
    i128_tensors["dec.0.ffn.down.q"] = bad_q
    save_file(i128_tensors, str(head_path), metadata=meta)
    with pytest.raises(ValueError, match="forbidden int8 code -128"):
        verify_cohere_bundle(b_ok, verify_sha256=False)

    zero_s_tensors = dict(orig_tensors)
    zero_s = zero_s_tensors["dec.0.ffn.down.scale"].copy()
    zero_s[0] = 0.0
    nz_q = zero_s_tensors["dec.0.ffn.down.q"].copy()
    nz_q[0, 0] = 5
    zero_s_tensors["dec.0.ffn.down.scale"] = zero_s
    zero_s_tensors["dec.0.ffn.down.q"] = nz_q
    save_file(zero_s_tensors, str(head_path), metadata=meta)
    with pytest.raises(ValueError, match="zero-scale row"):
        verify_cohere_bundle(b_ok, verify_sha256=False)


def test_gptq_moment_psd_streaming_hessian_q8_parity_and_kl_tail_loss() -> None:
    exporter = _load_cohere_exporter()

    # 1. solve_moment_gptq_w4 rejects materially indefinite moment diag([1, -0.5]).
    m_indef = np.diag([1.0, -0.5])
    w_indef = np.zeros((32, 2), dtype=np.float32)
    w_indef[:, 1] = np.arange(32, dtype=np.float32)
    with pytest.raises(ValueError, match="indefinite"):
        solve_moment_gptq_w4(w_indef, m_indef)

    # 2. negative col_weights and negative Cholesky diagonals rejected cleanly.
    with pytest.raises(ValueError, match="non-negative"):
        weighted_kmeans_1d_fp16(np.ones((2, 4)), np.array([1.0, -0.1, 1.0, 1.0]))
    with pytest.raises(ValueError, match="negative diagonal"):
        cholesky_hessian_inv_upper(np.diag([1.0, -0.25]))

    # 3. centered_covariance returns strictly PSD/PD matrix when jitter is needed.
    eps_neg = np.array([[1.0, 0.0], [0.0, -5e-13]], dtype=np.float64)
    cov_fixed = centered_covariance(eps_neg, np.zeros(2))
    assert float(np.min(np.linalg.eigvalsh(cov_fixed))) >= 0.0

    # 4. Chan-Golub-LeVeque StreamingHessian preserves variance under large 4096.0 offset.
    rng = np.random.default_rng(1234)
    x_chunks = [4096.0 + rng.normal(0.0, 1e-2, size=(64, 8)) for _ in range(4)]
    sh = exporter.StreamingHessian(8)
    for ch in x_chunks:
        sh.update(ch)
    all_x = np.concatenate(x_chunks, axis=0)
    exact_cov = np.cov(all_x, rowvar=False, ddof=0)
    np.testing.assert_allclose(sh.covariance(), exact_cov, rtol=1e-10, atol=1e-14)
    sh_a, sh_b = exporter.StreamingHessian(8), exporter.StreamingHessian(8)
    for ch in x_chunks[:2]:
        sh_a.update(ch)
    for ch in x_chunks[2:]:
        sh_b.update(ch)
    sh_a.merge(sh_b)
    np.testing.assert_allclose(sh_a.covariance(), exact_cov, rtol=1e-10, atol=1e-14)

    # 5. _simulate_q8_per_channel matches CoreML FP16 rounding arithmetic on tie witness.
    w_witness = np.array([[0.55078125, -0.1669921875]], dtype=np.float32)
    s_witness = np.float16(w_witness.max() / 127.0)
    q_sim = np.rint(exporter.simulate_q8_per_channel(w_witness) / s_witness)
    q_mil = np.rint(w_witness.astype(np.float16) / s_witness)
    assert np.array_equal(q_sim, q_mil)

    # 6. teacher_student_kl_loss penalizes probability escaping outside teacher top-K while keeping 0 at identity.
    t_vec = np.array([2.0, 1.0, 0.0])
    s_bad = np.array([2.0, 1.0, 100.0])
    assert teacher_student_kl_loss(t_vec, s_bad, temperature=1.0, top_k=2) > 80.0
    assert teacher_student_kl_loss(t_vec, t_vec, temperature=1.0, top_k=2) == pytest.approx(0.0, abs=1e-12)

    # 7. Subspace top-1 singular energy catches orthogonal dominant singular spike.
    w_trap = np.ones((64, 64), dtype=np.float32)
    w_trap[1::2] *= -1.0
    w_trap[0, ::2] = -1.0
    w_trap[0] *= 1.125
    assert top1_singular_energy_ratio(w_trap) > 0.90


def test_cohere_pipeline_baseline_config_cross_precision_and_homebrew_livecheck(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    items = [
        am.score_row(
            {"id": f"c{i}", "category": "clean", "wav": f"/t/{i}.wav", "ref": "hello world"},
            {"wav": f"/t/{i}.wav", "text": "hello world", "eval_count": 1, "encoder_ms": 5.0,
             "total_ms": 8.0, "audio_s": 1.0, "duty_pct": 0.5},
        )
        for i in range(4)
    ]
    summary = am.summarize(items)
    base_q8 = tmp_path / "base_q8.json"
    base_q8.write_text(json.dumps({"cohere-coreml:q8:batch": summary}), encoding="utf-8")

    def _fake_run(cmd: list[str], **_kwargs: object) -> subprocess.CompletedProcess[str]:
        out_path = Path(cmd[cmd.index("--json") + 1])
        out_path.parent.mkdir(parents=True, exist_ok=True)
        cfg = cmd[cmd.index("--configs") + 1]
        out_path.write_text(json.dumps({cfg: summary}), encoding="utf-8")
        return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

    monkeypatch.setattr(subprocess, "run", _fake_run)
    passed, rep = run_quality_and_bench_gates(
        staging_model_root=tmp_path,
        precision="q4",
        eval_stream_bin=tmp_path / "eval-stream",
        bench_bin=None,
        baseline_quality_json=base_q8,
        baseline_bench_json=None,
        baseline_quality_config="cohere-coreml:q8:batch",
        lang="en",
        snr_sweep=False,
        eval_mode="batch",
        artifacts_dir=tmp_path / "art",
    )
    assert passed is True and rep["compare"]["passed"] is True

    with pytest.raises(ValueError, match="--baseline-config"):
        run_quality_and_bench_gates(
            staging_model_root=tmp_path,
            precision="q4",
            eval_stream_bin=tmp_path / "eval-stream",
            bench_bin=None,
            baseline_quality_json=base_q8,
            baseline_bench_json=None,
            baseline_quality_config="cohere-coreml:q8:live",
            lang="en",
            snr_sweep=False,
            eval_mode="batch",
            artifacts_dir=tmp_path / "art_bad_mode",
        )

    formula_text = (REPO_ROOT / "Formula" / "ane-dictate.rb").read_text(encoding="utf-8")
    assert "strategy :git" in formula_text and "strategy :github_latest" not in formula_text
    assert re.search(r"regex\(/.*\\d", formula_text) is not None
    # Verify CohereConfig import stays sane in test scope
    assert CohereConfig.cohere_2b().enc_layers == 48


def test_rescaling_cannot_turn_changes_into_ties_or_collapse_bca() -> None:
    for unit in (1.0, 1e-14):
        sf = st.paired_sign_flip_test([unit] * 4)
        assert sf['n_nonzero'] == 4 and sf['p_value'] == 2 / 16
        r = st.paired_ratio_bootstrap([0, 0], [1, 1], [1, 2], [1, 1], scale=unit, n_resamples=200)
        np.testing.assert_allclose(np.array(r['ci_bca']) / unit, [1, 2])
    with pytest.raises(ValueError):
        st.paired_ratio_bootstrap([0], [1], [1], [1], scale=np.nan)


def test_ni_cannot_promote_below_bootstrap_resolution_or_without_uncertainty() -> None:
    r = st.paired_ratio_bootstrap([0, 0], [1, 1], [1, 2], [1, 1], scale=1, n_resamples=200)
    assert not st.tost_non_inferiority(r, margin=3, alpha=0.001)['passed']
    assert not st.tost_non_inferiority({'delta': 0}, margin=1)['passed']
    for bad in ({'se': np.nan}, {'se': -1}, {'_boot_sorted': [0, np.inf]}, {'_boot_sorted': [1, 0]},
                {'se': 0, 'ci_bca': [0, np.nan]}):
        with pytest.raises(ValueError):
            st.tost_non_inferiority({'delta': 0, **bad}, margin=1)


def test_paired_power_never_silently_becomes_unpaired() -> None:
    for b, d in (([1, 0], None), (None, [1, 1]), ([0, 0], [1, -1])):
        with pytest.raises(ValueError):
            st.minimum_detectable_effect([1, 0], [2, 2], b, d)
    assert st.minimum_detectable_effect([1, 0], [2, 2], [0, 0], [0, 0])['mde'] is None
    a, b = ([1, 0, 0], [2, 2, 0]), ([0, 0, 1], [1, 1, 2])
    assert st.minimum_detectable_effect(*a, *b)['mde'] == pytest.approx(st.minimum_detectable_effect(*b, *a)['mde'])


def test_calibration_and_mcnemar_reject_truthy_corruption() -> None:
    for bad in (np.nan, 'false', 2):
        with pytest.raises(ValueError):
            st.exact_mcnemar_test([bad], [True])
        with pytest.raises(ValueError):
            st.calibration_diagnostics([0.9], [bad])
    for kwargs in ({'confidence_level': 0}, {'target_risk': np.nan}):
        with pytest.raises(ValueError):
            st.calibration_diagnostics([0.9], [True], **kwargs)


def test_compare_requires_actual_text_and_calibration_on_each_measured_clip() -> None:
    rows = [{'id': str(i), 'ref': 'a', 'hyp': 'a'} for i in range(2)]
    measured = [dict(row, scored_word_confs=[0.99], scored_word_hits=[True]) for row in rows]
    report = eval_compare.compare_scored_items(measured, [measured[0], rows[1]], n_resamples=200)
    assert not report['gate']['passed'] and not report['gate']['ece_gate']['passed']
    # Empty hypothesis with present telemetry lists (scored_word_confs == []) must NOT trip missing-telemetry failure.
    empty_hyp = {'id': '1', 'ref': 'a', 'hyp': '', 'scored_word_confs': [], 'scored_word_hits': []}
    rep_empty_hyp = eval_compare.compare_scored_items(
        measured, [measured[0], empty_hyp], max_norm_wer_margin_pct=100.0, n_resamples=200
    )
    assert rep_empty_hyp['gate']['ece_gate']['passed'] is True
    assert rep_empty_hyp['gate']['latency_measurements_complete'] is True
    for bad in ({'id': '0', 'ref': 'a'}, {'id': '0', 'hyp': ''}, dict(rows[0], hyp=None),
                dict(measured[0], scored_word_hits=[])):
        with pytest.raises(ValueError):
            eval_compare.compare_scored_items([bad, rows[1]], [bad, rows[1]], n_resamples=200)
    near = [dict(row, scored_word_confs=[0.96996]) for row in measured]
    assert not eval_compare.compare_scored_items(measured, near, n_resamples=200)['gate']['passed']
    identical = eval_compare.compare_scored_items(rows, rows, alpha=.1, n_resamples=200)
    md = eval_compare.format_comparison_markdown(identical)
    assert '90% BCa' in md and '95% BCa' not in md


@pytest.mark.parametrize('corruption', ['empty', 'path', 'malformed', 'duplicate', 'padding', 'fp16_overflow'])
def test_mil_cannot_skip_corrupt_bindings(tmp_path: Path, corruption: str) -> None:
    pt = _load_pipeline_test_module()
    bundle = pt._make_synthetic_cohere_bundle(tmp_path / 'bundle', precision='q8', buckets=(16,))
    stage = bundle / 'encoder_t16.mlmodelc'
    mil = stage / 'model.mil'
    text = mil.read_text()
    if corruption == 'empty':
        mil.write_text('')
    elif corruption == 'path':
        mil.write_text(text.replace('weights/weight.bin', 'weights/other.bin', 1))
    elif corruption == 'malformed':
        mil.write_text(text.replace('offset = uint64(', 'offset = invalid(', 1))
    elif corruption == 'duplicate':
        line = next(line for line in text.splitlines() if 'BLOBFILE' in line)
        mil.write_text(text.replace(line, line + '\n' + line, 1))
    elif corruption == 'padding':
        blob = stage / 'weights' / 'weight.bin'
        data = bytearray(blob.read_bytes())
        struct.pack_into('<Q', data, 64 + 24, 4)
        blob.write_bytes(data)
    elif corruption == 'fp16_overflow':
        mil.write_text(text + 'fp16 extra = const()[name = string("extra"), val = fp16(70000)];\n')
    with pytest.raises(ValueError):
        audit_coreml_bundle_mil(bundle)
    with pytest.raises(ValueError):
        verify_cohere_bundle(bundle, verify_sha256=False)


def test_asr_weight_and_stat_gates_reject_nonfinite_dead_zero_collinear_and_negative_sentinels(
    tmp_path: Path,
) -> None:
    from ane_weights.cohere.spec import (
        _excess_kurtosis,
        build_encoder_q4_protection_plan,
        validate_control_token_vitality,
    )

    # 1. _excess_kurtosis & top1_singular_energy_ratio fail loudly on NaN/Inf (even for tiny <16 arrays).
    for bad_arr in (
        np.array([1.0, np.nan], dtype=np.float32),
        np.full((8, 8), np.nan, dtype=np.float32),
        np.full((8, 8), np.inf, dtype=np.float32),
    ):
        with pytest.raises(ValueError, match="Non-finite"):
            _excess_kurtosis(bad_arr)
        with pytest.raises(ValueError, match="Non-finite"):
            top1_singular_energy_ratio(bad_arr)

    # 2. build_encoder_q4_protection_plan rejects dead all-zero weights and partially supplied fused siblings.
    cfg = CohereConfig(enc_hidden=16, enc_layers=3, enc_heads=2, enc_ffn=32)
    with pytest.raises(ValueError, match="Dead all-zero encoder weight"):
        build_encoder_q4_protection_plan(
            cfg,
            {"encoder.layers.1.conv.pointwise_conv2.weight": np.zeros((16, 16, 1), dtype=np.float32)},
            precision="q4",
        )
    with pytest.raises(ValueError, match="partially supplied fused encoder weight"):
        build_encoder_q4_protection_plan(
            cfg,
            {"encoder.layers.1.feed_forward1.gate_proj.weight": np.ones((32, 16), dtype=np.float32)},
            precision="q4",
            require_complete_weights=True,
        )

    # 3. validate_control_token_vitality rejects pairwise collinear language/control tokens even at healthy norm.
    rng = np.random.default_rng(20261222)
    emb = rng.normal(0.0, 0.1, size=(64, 32)).astype(np.float32)
    ctrl_ids = {"<|en|>": 0, "<|de|>": 1, "<|pnc|>": 2, "<|nopnc|>": 3}
    for tid in ctrl_ids.values():
        v = rng.normal(0.0, 0.1, size=(32,)).astype(np.float32)
        emb[tid] = v / np.linalg.norm(v) * 0.8
    assert validate_control_token_vitality(
        emb, ctrl_ids, required_tokens=tuple(ctrl_ids)
    )["max_pairwise_control_cos"] < 0.985
    emb[1] = emb[0] * 1.02  # <|de|> collapses onto <|en|> direction while keeping high norm
    with pytest.raises(ValueError, match="Collinear/collapsed Cohere control token"):
        validate_control_token_vitality(emb, ctrl_ids, required_tokens=tuple(ctrl_ids))

    # 4. verify_cohere_bundle rejects dead all-zero Matrix8 projections, dead F32 norms, and dead MILBlob LUT/gammas.
    pt = _load_pipeline_test_module()
    b_dead = pt._make_synthetic_cohere_bundle(tmp_path / "dead_bundle", precision="q4", buckets=(16,))
    head_p = b_dead / "cpu_head.safetensors"
    with open(head_p, "rb") as f:
        hdr_len = struct.unpack("<Q", f.read(8))[0]
        meta = json.loads(f.read(hdr_len).decode("utf-8")).get("__metadata__")
    orig_t = load_file(str(head_p))

    dead_m8 = dict(orig_t)
    dead_m8["dec.0.self.qkv.scale"] = np.zeros_like(orig_t["dec.0.self.qkv.scale"])
    dead_m8["dec.0.self.qkv.q"] = np.zeros_like(orig_t["dec.0.self.qkv.q"])
    save_file(dead_m8, str(head_p), metadata=meta)
    with pytest.raises(ValueError, match="dead all-zero Matrix8"):
        verify_cohere_bundle(b_dead, verify_sha256=False)

    dead_norm = dict(orig_t)
    dead_norm["dec.final_norm"] = np.zeros_like(orig_t["dec.final_norm"])
    save_file(dead_norm, str(head_p), metadata=meta)
    with pytest.raises(ValueError, match="dead all-zero F32"):
        verify_cohere_bundle(b_dead, verify_sha256=False)
    save_file(orig_t, str(head_p), metadata=meta)

    # 5. paired_wer_bootstrap rejects negative/bool counts and is strictly cluster-order permutation invariant.
    base_c, cand_c = [], []
    for idx in range(8):
        spk = f"spk_{3 - (idx // 2)}"
        item = {"category": "speech", "name": f"c{idx}", "ref": "one two three four", "speaker_id": spk}
        base_c.append({**item, **am.wer_counts(item["ref"], "one two zero zero")})
        hyp_c = "one two three four" if idx % 3 else "zero zero zero zero"
        cand_c.append({**item, **am.wer_counts(item["ref"], hyp_c)})
    b_fwd = am.paired_wer_bootstrap(base_c, cand_c, n_boot=500, seed=42)
    b_rev = am.paired_wer_bootstrap(list(reversed(base_c)), list(reversed(cand_c)), n_boot=500, seed=42)
    assert b_fwd == b_rev
    bad_row = dict(base_c[0], norm_sub=-1)
    with pytest.raises(ValueError, match="non-negative"):
        am.paired_wer_bootstrap([bad_row, *base_c[1:]], cand_c, n_boot=100)

    # 6. evaluate_gate_metrics rejects negative (-1) or bool (False) sentinel counts on Gates 2-5.
    base_kw = dict(
        clean_wer_by_lang={"en": 2.0},
        cafe_live_wer_pct=8.0,
        cafe_blank_blackouts=0,
        multipiece_missing_clauses=0,
        nonspeech_words=0,
        batch_rtf=0.010,
        sticky_inf_events=0,
    )
    assert hg_mod.evaluate_gate_metrics(**base_kw)["passed"] is True
    for field, bad_v in (
        ("cafe_blank_blackouts", -1),
        ("cafe_blank_blackouts", False),
        ("multipiece_missing_clauses", -1),
        ("nonspeech_words", -1),
        ("nonspeech_words", False),
        ("sticky_inf_events", -1),
    ):
        assert hg_mod.evaluate_gate_metrics(**{**base_kw, field: bad_v})["passed"] is False


def test_canonical_weight_guard_cli_and_cohere_bundle_receipt(tmp_path: Path) -> None:
    from ane_weights.cli import main as ane_cli_main
    from ane_weights.weight_guard_cli import (
        run_canonical_weight_guard_gate,
        run_weight_guard_self_check,
        verify_weight_guard_receipt,
    )

    assert run_weight_guard_self_check()["status"] == "ok"

    pt = _load_pipeline_test_module()
    bundle = pt._make_synthetic_cohere_bundle(tmp_path / "wg_bundle", precision="q4", buckets=(16,))
    rcpt = tmp_path / "bundle_receipt.json"
    rep = run_canonical_weight_guard_gate(bundle, ane_fp16=True, receipt_path=rcpt)
    assert rep["passed"] is True
    assert rcpt.is_file()
    assert ane_cli_main(["weight-guard", "verify-receipt", str(rcpt)]) == 0

    # Mutating 1 byte of CoreML MILBlob weights/weight.bin invalidates the bundle Merkle receipt immediately.
    blob_path = bundle / "encoder_t16.mlmodelc" / "weights" / "weight.bin"
    blob_mut = bytearray(blob_path.read_bytes())
    blob_mut[-1] ^= 0x01
    blob_path.write_bytes(bytes(blob_mut))
    assert verify_weight_guard_receipt(rcpt)["valid"] is False
    assert ane_cli_main(["weight-guard", "verify-receipt", str(rcpt)]) == 1


def test_weight_guard_coreml_q8_lut_invariants_and_0644_atomic_permissions(tmp_path: Path) -> None:
    import stat
    import struct

    from ane_weights.cohere.hf_bundle import write_cohere_bundle_manifest
    from ane_weights.cohere.pipeline import record_file_in_bundle_manifest
    from ane_weights.vocab_learn import atomic_write_vocab_json
    from ane_weights.weight_guard_cli import audit_weight_artifact, emit_weight_guard_receipt

    # 1. Verify 0o644 world-readable permissions across all atomic tempfile writers (never 0o600).
    pt = _load_pipeline_test_module()
    bundle = pt._make_synthetic_cohere_bundle(tmp_path / "perm_bundle", precision="q4", buckets=(112,))
    write_cohere_bundle_manifest(bundle, precision="q4")
    extra_rep = bundle / "plan_report.json"
    extra_rep.write_text('{"precision": "q4"}\n', encoding="utf-8")
    record_file_in_bundle_manifest(bundle, extra_rep)
    assert stat.S_IMODE((bundle / "bundle_manifest.json").stat().st_mode) == 0o644

    rcpt_p = tmp_path / "perm_receipt.json"
    emit_weight_guard_receipt(bundle, ane_fp16=True, receipt_path=rcpt_p)
    assert stat.S_IMODE(rcpt_p.stat().st_mode) == 0o644

    voc_p = tmp_path / "vocab.json"
    atomic_write_vocab_json(voc_p, {"boost": 5.0, "hotwords": [], "replacements": {}})
    assert stat.S_IMODE(voc_p.stat().st_mode) == 0o644

    # 2. Verify _audit_coreml_stage catches Q8 -128, negative scale, zero-scale non-zero quant, and duplicate LUTs.
    def make_milblob(entries: list[tuple[int, bytes, int]]) -> tuple[bytes, list[int]]:
        buf = bytearray(64)
        struct.pack_into("<II", buf, 0, len(entries), 2)
        offs: list[int] = []
        for dtype, payload, pad_bits in entries:
            off = len(buf)
            offs.append(off)
            hdr = bytearray(64)
            struct.pack_into("<IIQQQ", hdr, 0, 0xDEADBEEF, dtype, len(payload), off + 64, pad_bits)
            buf.extend(hdr)
            buf.extend(payload)
            if len(buf) % 64:
                buf.extend(b"\x00" * (64 - len(buf) % 64))
        return bytes(buf), offs

    stage_dir = tmp_path / "bad_q8_lut.mlmodelc"
    (stage_dir / "weights").mkdir(parents=True)
    q8_data = np.array([[-128, 1], [0, 5]], dtype=np.int8)
    q8_scale = np.array([-0.5, 0.0], dtype=np.float16).reshape(2, 1, 1, 1)
    dup_lut = np.array([0.1, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7], dtype=np.float16).reshape(1, 1, 1, 1, 8, 1)
    idx_u3 = np.zeros((3,), dtype=np.uint8)
    blob, offs = make_milblob(
        [
            (4, q8_data.tobytes(), 0),
            (1, q8_scale.tobytes(), 0),
            (12, idx_u3.tobytes(), 0),
            (1, dup_lut.tobytes(), 0),
        ]
    )
    (stage_dir / "weights" / "weight.bin").write_bytes(blob)
    bf = "@model_path/weights/weight.bin"
    (stage_dir / "model.mil").write_text(
        "program(1.3)\n{\n"
        "    func main<ios18>(tensor<fp16, [1, 2, 1, 4]> x) {\n"
        f'        tensor<fp16, [2, 2, 1, 1]> w_q8 = constexpr_blockwise_shift_scale('
        f'data = tensor<int8, [2, 2, 1, 1]>(BLOBFILE(path = string("{bf}"), offset = uint64({offs[0]}))), '
        f'scale = tensor<fp16, [2, 1, 1, 1]>(BLOBFILE(path = string("{bf}"), offset = uint64({offs[1]}))))'
        '[name = string("w_q8")];\n'
        f'        tensor<fp16, [1, 8, 1, 1]> w_lut = constexpr_lut_to_dense('
        f'indices = tensor<uint3, [1, 8, 1, 1]>(BLOBFILE(path = string("{bf}"), offset = uint64({offs[2]}))), '
        f'lut = tensor<fp16, [1, 1, 1, 1, 8, 1]>(BLOBFILE(path = string("{bf}"), offset = uint64({offs[3]}))))'
        '[name = string("w_lut")];\n'
        '        tensor<fp16, [1, 2, 1, 4]> y = identity(x = x)[name = string("y")];\n'
        "    } -> (y);\n}\n",
        encoding="utf-8",
    )
    rep = audit_weight_artifact(stage_dir, ane_fp16=True)
    assert rep["passed"] is False
    codes = {i["code"] for i in rep["blocking_issues"]}
    assert {"negative_quant_scale", "forbidden_int8_neg128", "zero_scale_nonzero_quant"} <= codes
    adv_codes = {i["code"] for i in rep["advisory_issues"]}
    assert "duplicate_lut_centroids" in adv_codes

    # 3. Verify uncompiled .mlpackage (Data/com.apple.CoreML/model.mlmodel + weights/weight.bin),
    #    1/2/6-bit sub-byte MILBlob dtypes (9, 10, 13), and temp-dir receipt cache isolation.
    from ane_weights.mil_audit import decode_milblob_tensor, index_milblob_v2
    from ane_weights.weight_guard_cli import _default_receipt_path, verify_weight_guard_receipt

    pkg_dir = tmp_path / "touch_slm.mlpackage"
    pkg_core = pkg_dir / "Data" / "com.apple.CoreML"
    (pkg_core / "weights").mkdir(parents=True)
    (pkg_core / "model.mlmodel").write_bytes(b"\x08\x0c" + b"coreml_mlprogram_spec_placeholder")
    u1_payload = np.array([0b10100101], dtype=np.uint8).tobytes()
    u2_payload = np.array([0b11_10_01_00], dtype=np.uint8).tobytes()
    u6_payload = np.array([0xFF, 0x0F, 0x00], dtype=np.uint8).tobytes()  # 4 x 6-bit = 24 bits
    fp16_lut = np.linspace(-0.5, 0.5, 16, dtype=np.float16).tobytes()
    pkg_blob, pkg_offs = make_milblob(
        [
            (9, u1_payload, 0),
            (10, u2_payload, 0),
            (13, u6_payload, 0),
            (1, fp16_lut, 0),
        ]
    )
    pkg_blob_path = pkg_core / "weights" / "weight.bin"
    pkg_blob_path.write_bytes(pkg_blob)
    import mmap

    with pkg_blob_path.open("rb") as fh, mmap.mmap(fh.fileno(), 0, access=mmap.ACCESS_READ) as mm:
        recs = index_milblob_v2(mm, pkg_blob_path)
        assert decode_milblob_tensor(mm, recs, pkg_offs[0], (8,)).tolist() == [1, 0, 1, 0, 0, 1, 0, 1]
        assert decode_milblob_tensor(mm, recs, pkg_offs[1], (4,)).tolist() == [0, 1, 2, 3]
        assert decode_milblob_tensor(mm, recs, pkg_offs[2], (4,)).tolist() == [63, 63, 0, 0]

    pkg_rep = audit_weight_artifact(pkg_dir, ane_fp16=True)
    assert pkg_rep["passed"] is True and pkg_rep["tensors_checked"] == 4
    def_rcpt = _default_receipt_path(pkg_dir, pkg_rep["artifact_sha256"])
    assert def_rcpt.is_relative_to(tmp_path)
    sealed_pkg = emit_weight_guard_receipt(pkg_dir, audit_report=pkg_rep, ane_fp16=True)
    assert Path(sealed_pkg["receipt_path"]).is_relative_to(tmp_path)
    assert verify_weight_guard_receipt(sealed_pkg["receipt_path"])["valid"] is True

    # 4. Verify statistical weight guards: rank1_spectral_collapse, quant_underflow_collapse, heavy_tailed_kurtosis.
    from safetensors.numpy import save_file

    r1_st = tmp_path / "rank1_collapse.safetensors"
    u = np.arange(1, 17, dtype=np.float32)[:, None] * 0.05
    v = np.arange(1, 33, dtype=np.float32)[None, :] * 0.05
    save_file({"enc.0.att.weight": u @ v}, str(r1_st))
    rep_r1_soft = audit_weight_artifact(r1_st, ane_fp16=True, strict_trained=False)
    assert rep_r1_soft["passed"] is True
    assert any(i["code"] == "rank1_spectral_collapse" for i in rep_r1_soft["advisory_issues"])
    rep_r1_strict = audit_weight_artifact(r1_st, ane_fp16=True, strict_trained=True)
    assert rep_r1_strict["passed"] is False and rep_r1_strict["exit_code"] == 2
    assert any(i["code"] == "rank1_spectral_collapse" for i in rep_r1_strict["blocking_issues"])

    ht_st = tmp_path / "heavy_tail.safetensors"
    rng = np.random.default_rng(123)
    w_ht = (rng.standard_normal((64, 128)) * 0.01).astype(np.float32)
    for d_i in range(4):
        w_ht[d_i, d_i] = 0.85  # 4 orthogonal super-Gaussian spikes -> stable_rank > 4.0, kurtosis > 1200
    save_file({"enc.6.ff2_down.weight": w_ht}, str(ht_st))
    rep_ht = audit_weight_artifact(ht_st, ane_fp16=True, strict_trained=True)
    assert rep_ht["passed"] is True
    assert any(i["code"] == "heavy_tailed_kurtosis" for i in rep_ht["advisory_issues"])

    crush_i8 = tmp_path / "crush_i8.safetensors"
    q8 = np.zeros((16, 32), dtype=np.int8)
    q8[0, 0] = 127  # 511/512 = 99.8% zero underflow from outlier scale crush
    s8 = np.full((16,), 0.5, dtype=np.float32)
    save_file({"dec.lm_head.q": q8, "dec.lm_head.scale": s8}, str(crush_i8))
    rep_crush = audit_weight_artifact(crush_i8, ane_fp16=True)
    assert rep_crush["passed"] is False and rep_crush["exit_code"] == 2
    assert any(i["code"] == "quant_underflow_collapse" for i in rep_crush["blocking_issues"])

    # Bimodal [K_scales; V_scales] .s4 scale tensors have excess kurtosis ~ -2.0 and must never trigger
    # strict_trained untrained_uniform_weights.
    bimodal_kv = tmp_path / "bimodal_kv.safetensors"
    rng_kv = np.random.default_rng(77)
    s4_a = np.concatenate([np.full((16, 16), 0.008, dtype=np.float16), np.full((16, 16), 0.002, dtype=np.float16)])
    s4_b = np.concatenate([np.full((16, 16), 0.009, dtype=np.float16), np.full((16, 16), 0.002, dtype=np.float16)])
    nibs_lo = rng_kv.integers(1, 16, size=(32, 512), dtype=np.uint8)
    nibs_hi = rng_kv.integers(1, 16, size=(32, 512), dtype=np.uint8)
    q4_healthy = nibs_lo | (nibs_hi << np.uint8(4))
    save_file(
        {
            "dec.0.cross.kv.q4": q4_healthy,
            "dec.0.cross.kv.s4": s4_a,
            "dec.1.cross.kv.q4": q4_healthy,
            "dec.1.cross.kv.s4": s4_b,
        },
        str(bimodal_kv),
    )
    rep_bimodal = audit_weight_artifact(bimodal_kv, ane_fp16=True, strict_trained=True)
    assert rep_bimodal["passed"] is True, f"bimodal .s4 scales falsely rejected: {rep_bimodal}"


def test_ane_binary_point_guard_lut_dedup_decoder_gauge_w2_and_w1a5(tmp_path: Path) -> None:
    from ane_weights.cohere.cpu_head_export import export_cpu_head_and_vocab
    from ane_weights.cohere.quant_pack import (
        dequantize_matrix1_b64,
        exact_q2_lut_fn,
        pack_q4_lut_tensor,
        quantize_matrix1_b64,
    )
    from ane_weights.cohere.spec import (
        DECODER_SWIGLU_GAUGE,
        DecoderQ4Policy,
        PrecisionTier,
        estimate_bundle_footprint_bytes,
        validate_encoder_op_precision_tiers,
    )
    from ane_weights.gptq import gptq_quantize_matrix
    from ane_weights.safetensors_io import read_safetensors_metadata
    from ane_weights.weight_guard_cli import audit_weight_artifact

    # 1. CoreML private [ANEBinaryPoint = int32(B)] fails closed across weight_guard_cli, mil_audit, and cohere.audit.
    pt = _load_pipeline_test_module()
    b_bp = pt._make_synthetic_cohere_bundle(tmp_path / "bp_bundle", precision="q4", buckets=(16,))
    mil_p = b_bp / "encoder_t16.mlmodelc" / "model.mil"
    orig_mil = mil_p.read_text(encoding="utf-8")
    mil_p.write_text(orig_mil.replace("program(1.3)", "program(1.3) [ANEBinaryPoint = int32(20)]", 1), encoding="utf-8")
    wg_bp = audit_weight_artifact(b_bp, ane_fp16=True)
    assert wg_bp["passed"] is False
    assert any(i["code"] == "forbidden_ane_binary_point" for i in wg_bp["blocking_issues"])
    with pytest.raises(ValueError, match="ANEBinaryPoint"):
        audit_coreml_bundle_mil(b_bp)
    with pytest.raises(ValueError, match="ANEBinaryPoint"):
        verify_cohere_bundle(b_bp, verify_sha256=False)

    # 2. GPTQ cluster splitter reclaims unused LUT centroid slots (0 duplicate_lut_centroids) for 2-bit and 4-bit.
    rng = np.random.default_rng(20261223)
    w_skew = (rng.normal(0.0, 0.01, size=(32, 64)) ** 3).astype(np.float32)
    w_skew[0, 0] = 2.5
    w_skew[0, 1] = -2.5
    h_id = np.eye(64, dtype=np.float64)
    for k_lut in (4, 16):
        q_out = gptq_quantize_matrix(w_skew, h_id, "q4", group_size=32, n_centroids=k_lut).astype(np.float16)
        lut_f16, packed_u4, shape, gs = pack_q4_lut_tensor(q_out, group_size=32, n_centroids=k_lut)
        assert lut_f16.shape == (1, k_lut) and shape == (32, 64) and gs == 32 and packed_u4.size == 1024
        assert np.unique(lut_f16[0]).size == k_lut, f"Expected {k_lut} unique LUT centroids, got {lut_f16[0]}"
    lut2, idx2 = exact_q2_lut_fn(np.array([[-1.0, -0.2, 0.2, 1.0]], dtype=np.float16))
    assert lut2.shape == (4,) and int(np.max(idx2)) <= 3

    # 3. Matrix1 SVID+FBI round-trip + DECODER_SWIGLU_GAUGE = 8.0 + HYBRID_W1A5 cpu_head export & strict audit.
    w_g = rng.normal(0.0, 0.05, size=(67, 128)).astype(np.float32) * np.linspace(0.5, 2.5, 128, dtype=np.float32)
    w1, s1, b1, g1 = quantize_matrix1_b64(w_g)
    assert w1.shape == (3, 2 * 256) and s1.shape == (67, 2) and b1.shape == (67, 2) and g1.shape == (128,)
    w_rec = dequantize_matrix1_b64(w1, s1, b1, g1)
    cos_1b = float(np.sum(w_g * w_rec) / (np.linalg.norm(w_g) * np.linalg.norm(w_rec)))
    assert cos_1b > 0.60

    assert DECODER_SWIGLU_GAUGE == 8.0
    model_dir = pt._make_minimal_cohere_checkpoint_dir(tmp_path / "src_m", filename="model.stock.safetensors")
    cfg_m = pt.inspect_cohere_checkpoint(model_dir).config
    # Expand dimensions to multiples of 64 so Matrix4/Matrix1 block-64 export runs end-to-end.
    cfg_64 = CohereConfig(
        enc_hidden=64,
        enc_layers=2,
        enc_heads=2,
        enc_ffn=128,
        mel_bins=128,
        subsampling_channels=256,
        dec_hidden=64,
        dec_layers=1,
        dec_q_heads=2,
        dec_kv_heads=1,
        dec_head_dim=32,
        dec_ffn=128,
        dec_vocab=cfg_m.dec_vocab,
    )
    raw_st = load_file(model_dir / "model.stock.safetensors")
    emb_src = raw_st["transf_decoder._decoder.embedding.token_embedding.weight"]
    emb_64 = np.zeros((cfg_m.dec_vocab, 64), dtype=np.float32)
    emb_64[:, : emb_src.shape[1]] = emb_src
    emb_64[:, emb_src.shape[1] :] = rng.normal(0.0, 0.05, size=(cfg_m.dec_vocab, 64 - emb_src.shape[1])).astype(
        np.float32
    )
    weights_64: dict[str, np.ndarray] = {
        "preprocessor.featurizer.fb": rng.uniform(0.01, 1.0, size=(128, 257)).astype(np.float32),
        "preprocessor.featurizer.window": np.hanning(400).astype(np.float32),
        "encoder.pre_encode.conv.0.weight": rng.normal(0, 0.05, (256, 1, 3, 3)).astype(np.float32),
        "encoder.pre_encode.conv.0.bias": np.zeros((256,), dtype=np.float32),
        "encoder.pre_encode.conv.2.weight": rng.normal(0, 0.05, (256, 1, 3, 3)).astype(np.float32),
        "encoder.pre_encode.conv.2.bias": np.zeros((256,), dtype=np.float32),
        "encoder.pre_encode.conv.3.weight": rng.normal(0, 0.05, (256, 256, 1, 1)).astype(np.float32),
        "encoder.pre_encode.conv.3.bias": np.zeros((256,), dtype=np.float32),
        "encoder.pre_encode.conv.5.weight": rng.normal(0, 0.05, (256, 1, 3, 3)).astype(np.float32),
        "encoder.pre_encode.conv.5.bias": np.zeros((256,), dtype=np.float32),
        "encoder.pre_encode.conv.6.weight": rng.normal(0, 0.05, (256, 256, 1, 1)).astype(np.float32),
        "encoder.pre_encode.conv.6.bias": np.zeros((256,), dtype=np.float32),
        "encoder.pre_encode.out.weight": rng.normal(0, 0.02, (64, 4096)).astype(np.float32),
        "encoder.pre_encode.out.bias": np.zeros((64,), dtype=np.float32),
        "transf_decoder._decoder.embedding.token_embedding.weight": emb_64,
        "transf_decoder._decoder.encoder_bridge.weight": np.eye(64, 64, dtype=np.float32),
        "transf_decoder._decoder.final_norm.weight": np.ones((64,), dtype=np.float32),
        "transf_decoder._decoder.layers.0.self_norm.weight": np.ones((64,), dtype=np.float32),
        "transf_decoder._decoder.layers.0.self_attention.q_proj.weight": rng.normal(0, 0.1, (64, 64)).astype(
            np.float32
        ),
        "transf_decoder._decoder.layers.0.self_attention.k_proj.weight": rng.normal(0, 0.1, (32, 64)).astype(
            np.float32
        ),
        "transf_decoder._decoder.layers.0.self_attention.v_proj.weight": rng.normal(0, 0.1, (32, 64)).astype(
            np.float32
        ),
        "transf_decoder._decoder.layers.0.self_attention.o_proj.weight": rng.normal(0, 0.1, (64, 64)).astype(
            np.float32
        ),
        "transf_decoder._decoder.layers.0.self_attention.q_norm.weight": np.ones((32,), dtype=np.float32),
        "transf_decoder._decoder.layers.0.self_attention.k_norm.weight": np.ones((32,), dtype=np.float32),
        "transf_decoder._decoder.layers.0.cross_norm.weight": np.ones((64,), dtype=np.float32),
        "transf_decoder._decoder.layers.0.cross_attention.q_proj.weight": rng.normal(0, 0.1, (64, 64)).astype(
            np.float32
        ),
        "transf_decoder._decoder.layers.0.cross_attention.k_proj.weight": rng.normal(0, 0.1, (64, 64)).astype(
            np.float32
        ),
        "transf_decoder._decoder.layers.0.cross_attention.v_proj.weight": rng.normal(0, 0.1, (64, 64)).astype(
            np.float32
        ),
        "transf_decoder._decoder.layers.0.cross_attention.o_proj.weight": rng.normal(0, 0.1, (64, 64)).astype(
            np.float32
        ),
        "transf_decoder._decoder.layers.0.cross_attention.q_norm.weight": np.ones((32,), dtype=np.float32),
        "transf_decoder._decoder.layers.0.cross_attention.k_norm.weight": np.ones((32,), dtype=np.float32),
        "transf_decoder._decoder.layers.0.ffn_norm.weight": np.ones((64,), dtype=np.float32),
        "transf_decoder._decoder.layers.0.ffn.gate_proj.weight": rng.normal(0, 0.1, (128, 64)).astype(np.float32),
        "transf_decoder._decoder.layers.0.ffn.up_proj.weight": rng.normal(0, 0.4, (128, 64)).astype(np.float32),
        "transf_decoder._decoder.layers.0.ffn.down_proj.weight": rng.normal(0, 0.007, (64, 128)).astype(np.float32),
    }
    out_v4 = tmp_path / "out_v4"
    export_cpu_head_and_vocab(
        model_dir,
        weights_64,
        cfg_64,
        out_v4,
        decoder_q4_policy=DecoderQ4Policy.HYBRID_W1A5,
    )
    meta_v4 = read_safetensors_metadata(out_v4 / "cpu_head.safetensors")
    assert meta_v4["schema_version"] == "cohere_cpu_head_v4_w1a5"
    assert meta_v4["decoder_swiglu_gauge"] == "8.0"
    wg_v4 = audit_weight_artifact(out_v4 / "cpu_head.safetensors", ane_fp16=True, strict_trained=True)
    assert wg_v4["passed"] is True, f"v4_w1a5 failed strict weight_guard: {wg_v4}"

    # 4. PrecisionTier.W2_LUT & HYBRID_W1A5 footprint & op-tier validation.
    fp_i8 = estimate_bundle_footprint_bytes(CohereConfig.cohere_2b(), decoder_q4_policy=DecoderQ4Policy.NONE)
    fp_q4 = estimate_bundle_footprint_bytes(CohereConfig.cohere_2b(), decoder_q4_policy=DecoderQ4Policy.ALL)
    fp_w1 = estimate_bundle_footprint_bytes(CohereConfig.cohere_2b(), decoder_q4_policy=DecoderQ4Policy.HYBRID_W1A5)
    assert fp_w1["decoder_body_bytes"] < fp_q4["decoder_body_bytes"] - 19_000_000
    assert fp_w1["decoder_body_bytes"] < fp_i8["decoder_body_bytes"] - 80_000_000
    res_tiers = validate_encoder_op_precision_tiers(
        {
            "l0_ff1_gu": PrecisionTier.Q8_CHANNEL,
            "l1_ff1_gu": PrecisionTier.W2_LUT,
            "l2_ff1_gu": PrecisionTier.W1_LUT,
        },
        {"l0_ff1_gu": 10.0, "l1_ff1_gu": 12.0, "l2_ff1_gu": 15.0},
        precision="q4",
    )
    assert res_tiers["tier_counts"]["w2_lut"] == 1 and res_tiers["tier_counts"]["w1_lut"] == 1

    # 5. 1-Bit statistical weight tests (rank-1 Rademacher Matrix1, partial bit-collapse, bimodal QAT float pass)
    from ane_weights.cohere.qat_heal import heal_encoder_bridge_procrustes, qat_retrain_conformer_layers
    from ane_weights.cohere.quant_pack import exact_q1_lut_fn
    from ane_weights.interp.solver import SimQuantMode, quantize_weight_f64

    lut1, idx1 = exact_q1_lut_fn(np.array([[-0.5, 0.5, -0.5, 0.5]], dtype=np.float16))
    assert lut1.shape == (2,) and int(np.max(idx1)) <= 1
    p_lut1, p_u4_1, p_sh1, p_gs1 = pack_q4_lut_tensor(
        np.where(rng.standard_normal((8, 64)) >= 0.0, 0.25, -0.25).astype(np.float16),
        group_size=1,
        n_centroids=2,
    )
    assert p_lut1.shape == (8, 2) and p_sh1 == (8, 64) and p_gs1 == 1 and p_u4_1.size == 256

    u_sgn = np.where(np.arange(32) % 2 == 0, 1.0, -1.0)[:, None].astype(np.float32)
    v_sgn = np.where(np.arange(64) % 2 == 0, 1.0, -1.0)[None, :].astype(np.float32)
    r1_w1, r1_s1, r1_b1, r1_g1 = quantize_matrix1_b64(0.15 * (u_sgn @ v_sgn))
    r1_m1_path = tmp_path / "m1_rademacher_rank1.safetensors"
    save_file(
        {
            "dec.1.self.o.w1": r1_w1,
            "dec.1.self.o.s1": r1_s1,
            "dec.1.self.o.b1": r1_b1,
            "dec.1.self.o.g1": r1_g1,
        },
        str(r1_m1_path),
    )
    wg_m1_r1 = audit_weight_artifact(r1_m1_path, ane_fp16=True, strict_trained=True)
    assert wg_m1_r1["passed"] is False
    assert any(i["code"] == "rank1_spectral_collapse" for i in wg_m1_r1["blocking_issues"])

    qat_f_path = tmp_path / "bimodal_qat_float.safetensors"
    save_file(
        {
            "enc.0.a.weight": (
                np.where(rng.standard_normal((32, 32)) >= 0.0, 0.11, -0.11) * np.linspace(0.8, 1.2, 32)[:, None]
            ).astype(np.float32),
            "enc.0.b.weight": (
                np.where(rng.standard_normal((32, 32)) >= 0.0, 0.08, -0.08) * np.linspace(0.7, 1.3, 32)[None, :]
            ).astype(np.float32),
        },
        str(qat_f_path),
    )
    assert audit_weight_artifact(qat_f_path, ane_fp16=True, strict_trained=True)["passed"] is True

    w_sim = rng.normal(0.0, 0.08, size=(32, 64))
    q_m4 = quantize_weight_f64(w_sim, SimQuantMode.BF16_MATRIX4)
    q_m1 = quantize_weight_f64(w_sim, SimQuantMode.BF16_W1A5)
    assert q_m4.shape == (32, 64) and q_m1.shape == (32, 64)
    assert float(np.sum(w_sim * q_m1) / (np.linalg.norm(w_sim) * np.linalg.norm(q_m1))) > 0.65

    w_br = rng.normal(0.0, 0.05, size=(32, 64)).astype(np.float32)
    ht_frames = [rng.normal(0.0, 1.0, size=(80, 64)).astype(np.float32) for _ in range(3)]
    rot_drift = np.eye(64, dtype=np.float32) + np.float32(0.18) * rng.normal(0.0, 0.2, size=(64, 64)).astype(
        np.float32
    )
    hs_frames = [h @ rot_drift + rng.normal(0.0, 0.05, size=h.shape).astype(np.float32) for h in ht_frames]
    br_res = heal_encoder_bridge_procrustes(
        w_br, hs_frames[:2], ht_frames[:2], student_val=hs_frames[2:], teacher_val=ht_frames[2:]
    )
    assert br_res.promoted is True and br_res.val_rel_err_after < br_res.val_rel_err_before

    cfg_qat = CohereConfig(enc_hidden=64, enc_layers=1, enc_heads=2, enc_ffn=128)
    p0 = "encoder.layers.0."
    w_qat: dict[str, np.ndarray] = {
        p0 + "norm_feed_forward1.weight": np.ones(64, dtype=np.float32),
        p0 + "feed_forward1.gate_proj.weight": rng.normal(0, 0.12, (128, 64)).astype(np.float32),
        p0 + "feed_forward1.gate_proj.bias": np.zeros(128, dtype=np.float32),
        p0 + "feed_forward1.up_proj.weight": rng.normal(0, 0.12, (128, 64)).astype(np.float32),
        p0 + "feed_forward1.up_proj.bias": np.zeros(128, dtype=np.float32),
        p0 + "feed_forward1.down_proj.weight": rng.normal(0, 0.08, (64, 128)).astype(np.float32),
        p0 + "feed_forward1.down_proj.bias": np.zeros(64, dtype=np.float32),
        p0 + "norm_self_att.weight": np.ones(64, dtype=np.float32),
        p0 + "self_attn.linear_q.weight": rng.normal(0, 0.12, (64, 64)).astype(np.float32),
        p0 + "self_attn.linear_k.weight": rng.normal(0, 0.12, (64, 64)).astype(np.float32),
        p0 + "self_attn.linear_v.weight": rng.normal(0, 0.12, (64, 64)).astype(np.float32),
        p0 + "self_attn.q_norm.weight": np.ones(32, dtype=np.float32),
        p0 + "self_attn.k_norm.weight": np.ones(32, dtype=np.float32),
        p0 + "self_attn.linear_out.weight": rng.normal(0, 0.10, (64, 64)).astype(np.float32),
        p0 + "self_attn.linear_out.bias": np.zeros(64, dtype=np.float32),
        p0 + "norm_conv.weight": np.ones(64, dtype=np.float32),
        p0 + "conv.pointwise_conv1.weight": rng.normal(0, 0.12, (128, 64, 1)).astype(np.float32),
        p0 + "conv.pointwise_conv1.bias": np.zeros(128, dtype=np.float32),
        p0 + "conv.depthwise_conv.weight": rng.normal(0, 0.10, (64, 1, 9)).astype(np.float32),
        p0 + "conv.depthwise_conv.bias": np.zeros(64, dtype=np.float32),
        p0 + "conv.batch_norm.weight": np.ones(64, dtype=np.float32),
        p0 + "conv.batch_norm.bias": np.zeros(64, dtype=np.float32),
        p0 + "conv.batch_norm.running_mean": np.zeros(64, dtype=np.float32),
        p0 + "conv.batch_norm.running_var": np.ones(64, dtype=np.float32),
        p0 + "conv.pointwise_conv2.weight": rng.normal(0, 0.10, (64, 64, 1)).astype(np.float32),
        p0 + "conv.pointwise_conv2.bias": np.zeros(64, dtype=np.float32),
        p0 + "norm_feed_forward2.weight": np.ones(64, dtype=np.float32),
        p0 + "feed_forward2.gate_proj.weight": rng.normal(0, 0.12, (128, 64)).astype(np.float32),
        p0 + "feed_forward2.gate_proj.bias": np.zeros(128, dtype=np.float32),
        p0 + "feed_forward2.up_proj.weight": rng.normal(0, 0.12, (128, 64)).astype(np.float32),
        p0 + "feed_forward2.up_proj.bias": np.zeros(128, dtype=np.float32),
        p0 + "feed_forward2.down_proj.weight": rng.normal(0, 0.08, (64, 128)).astype(np.float32),
        p0 + "feed_forward2.down_proj.bias": np.zeros(64, dtype=np.float32),
    }
    tiers_1b = {
        f"l0_{s}": PrecisionTier.W1_LUT
        for s in ("ff1_gu", "ff1_down", "qkv", "att_out", "pw1", "pw2", "ff2_gu", "ff2_down")
    }
    h_init_qat = [rng.normal(0, 1.0, (24, 64)).astype(np.float32) for _ in range(3)]
    from ane_weights.cohere.qat_heal import project_distinct_fp16_lut, ste_free_row_lut_quantize

    dup_c = np.array([[0.10, 0.10, 0.10, 0.10], [-0.25, -0.25, 0.25, 0.25]], dtype=np.float32)
    proj_c = project_distinct_fp16_lut(dup_c)
    assert proj_c.dtype == np.float16 and proj_c.shape == (2, 4)
    assert all(np.unique(proj_c[r]).size == 4 for r in range(2))
    wq_f, cq_f, idx_f, _, bw_f = ste_free_row_lut_quantize(rng.normal(0, 0.2, (2, 32)).astype(np.float32), dup_c)
    assert wq_f.shape == (2, 32) and cq_f.shape == (2, 4) and idx_f.max() <= 3 and np.all(bw_f > 0)

    packed_1b, biases_1b, norms_1b, qat_rep = qat_retrain_conformer_layers(
        w_qat, cfg_qat, h_init_qat, tiers_1b, steps_per_layer=16, batch_clips=3
    )
    assert len(packed_1b) == 8 and len(biases_1b) == 7 and len(norms_1b) == 4
    assert qat_rep["validated_on_holdout"] is False
    assert qat_rep["mean_rel_mse_after"] < qat_rep["mean_rel_mse_before"]

    # 6. Regression checks: matrix1_w1a5_round_f64 exact parity, QAT holdout + post-scale distinct centroids,
    #    encoder_gptq w1_group_rows validation, and mil_encoder rejecting W1_LUT with per_tensor w4_row_scales.
    from ane_weights.cohere.encoder_gptq import run_sequential_cohere_gptq_w4
    from ane_weights.cohere.mil_encoder import build_stage_mil_program, compress_cohere_encoder
    from ane_weights.cohere.quant_pack import dequantize_matrix1_b64

    w_par = rng.normal(0.0, 0.08, size=(32, 128)).astype(np.float32)
    w_ref_deq = dequantize_matrix1_b64(*quantize_matrix1_b64(w_par)).astype(np.float64)
    w_sim_deq = quantize_weight_f64(w_par, SimQuantMode.BF16_W1A5)
    # matrix1_w1a5_round_f64 matches quantize_matrix1_b64 on FP32 inputs (quantize_weight_f64 applies BF16 pre-round).
    from ane_weights.interp.solver import matrix1_w1a5_round_f64

    np.testing.assert_allclose(matrix1_w1a5_round_f64(w_par), w_ref_deq, rtol=0.0, atol=0.0)
    assert w_sim_deq.shape == w_par.shape

    h_val_qat = [rng.normal(0, 1.0, (24, 64)).astype(np.float32) for _ in range(2)]
    cfg_small_scale = CohereConfig(enc_hidden=64, enc_layers=1, enc_heads=2, enc_ffn=128)
    packed_val, _, _, qat_val_rep = qat_retrain_conformer_layers(
        w_qat, cfg_small_scale, h_init_qat, tiers_1b, val_hidden_states=h_val_qat, steps_per_layer=6, batch_clips=3
    )
    assert qat_val_rep["validated_on_holdout"] is True
    assert "val_rel_mse_before" in qat_val_rep["layers"]["l0"]
    assert "val_rel_mse_after" in qat_val_rep["layers"]["l0"]
    # Exported ANE centroids must stay strictly distinct even for scaled ops (ff1_down/ff2_down/pw2).
    for op_k_check in ("l0_ff1_down", "l0_ff2_down", "l0_pw2", "l0_att_out", "l0_qkv"):
        lut_exported, _ = packed_val.unpack_lut_and_indices(op_k_check)
        for r_i in range(lut_exported.shape[0]):
            assert np.unique(lut_exported[r_i]).size == 2, f"{op_k_check} row {r_i} collapsed after scaling"

    with pytest.raises(ValueError, match="Invalid GPTQ block/group/centroid config"):
        run_sequential_cohere_gptq_w4(
            w_qat,
            cfg_qat,
            initial_hidden_states=h_init_qat,
            q4_plan={k: (v, "w1_lut_test") for k, v in tiers_1b.items()},
            w1_group_rows=0,
        )

    stage_mil = build_stage_mil_program(
        w_qat, cfg_qat, layer_start=0, layer_end=1, t_frames=16, include_final_norm=False, include_attn_mask=True
    )
    with pytest.raises(ValueError, match="unsupported for W1_LUT"):
        compress_cohere_encoder(
            stage_mil,
            cfg_qat,
            precision="q4",
            layer_start=0,
            layer_end=1,
            w1_ops={"l0_ff1_gu"},
            w4_row_scales={"l0_ff1_gu": np.ones(128, dtype=np.float32)},
        )
