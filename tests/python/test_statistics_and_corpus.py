"""Tests for multilingual ITN normalization, aligned punctuation F1, paired statistics, and corpus audit."""

from __future__ import annotations

import itertools
import json
from pathlib import Path

import numpy as np
import pytest

from ane_weights import acoustics as ac
from ane_weights import asr_metrics as am
from ane_weights import cli
from ane_weights import corpus_audit as ca
from ane_weights import distill_ane as da
from ane_weights import statistics as st
from ane_weights.audio import write_wav_f32
from ane_weights.eval import health_gates as hg
from ane_weights.types import D_MODEL, DURATIONS, PRED_DIM, RATE, SUB_CHANNELS, SUB_FREQ, VOCAB

# --- 1. Multilingual canonical ITN normalization & positional punctuation F1 -------------------------------


@pytest.mark.parametrize(
    ("lang", "written", "spoken"),
    [
        (
            "de",
            "Dr. Müller zahlt 250 € um 14:30 Uhr in der Straße.",
            "doktor müller zahlt zwei hundert fünfzig euro um vierzehn uhr dreissig in der strasse",
        ),
        (
            "de",
            "Wir prüfen z. B. 1.000 Pakete bzw. 3,5% Verlust.",
            "wir prüfen zum beispiel tausend pakete beziehungsweise drei komma fünf prozent verlust",
        ),
        (
            "de",
            "21 Äpfel und zweihundertfünfzig Birnen",
            "einundzwanzig äpfel und zwei hundert fünfzig birnen",
        ),
        (
            "fr",
            "M. Dupont vérifie l'avion qu'il prend à 16h30 pour 80 €.",
            "monsieur dupont vérifie l avion qu il prend à seize heures trente pour quatre vingt euros",
        ),
        (
            "fr",
            "Quatre-vingts passagers et 3,5 % de marge.",
            "quatre vingt passagers et trois virgule cinq pourcent de marge",
        ),
        (
            "es",
            "¿Cuándo revisa la Dra. Gómez los 350 € y el 15%?",
            "cuándo revisa la doctora gómez los trescientos cincuenta euros y el quince por ciento",
        ),
        (
            "it",
            "Il Dott. Rossi controlla l'aggiornamento dell'ultima versione alle 18:15 per 2.500 €.",
            "il dottore rossi controlla l aggiornamento dell ultima versione alle diciotto quindici "
            "per due mila cinque cento euro",
        ),
        (
            "nl",
            "Dhr. Jansen stuurt 't rapport om 15:45 met 250 € korting.",
            "de heer jansen stuurt het rapport om vijftien vijfenveertig met twee honderd vijftig euro korting",
        ),
        (
            "en",
            "It costs €50 or £1.05, up to €2 million.",
            "it costs fifty euros or one pound five pence up to two million euros",
        ),
    ],
)
def test_multilingual_canonical_itn_normalization(lang: str, written: str, spoken: str) -> None:
    norm_written = am.normalize_asr_words(written, lang=lang)
    norm_spoken = am.normalize_asr_words(spoken, lang=lang)
    assert norm_written == spoken.split()
    assert norm_spoken == norm_written


def test_multilingual_detect_and_invalid_language_rejection() -> None:
    assert am.detect_norm_language("Können Sie das Paket um 8 Uhr prüfen?") == "de"
    assert am.detect_norm_language("¿Dónde está la estación central?") == "es"
    assert am.detect_norm_language("Bonjour, la réunion commence dans la salle.") == "fr"
    assert am.normalize_asr_words("Um 8 Uhr in der Straße", lang="detect") == [
        "um", "acht", "uhr", "in", "der", "strasse"
    ]
    with pytest.raises(ValueError, match="unsupported normalization language"):
        am.normalize_asr_words("hello", lang="xx_unknown")


def test_positional_aligned_punct_catches_misplaced_marks_and_tracks_questions() -> None:
    ref = "One, two three. Really? Yes!"
    misplaced_comma = "One two, three. Really? Yes!"
    assert am.punct_f1_counts("One, two three.", "One two, three.") == (2, 2, 2)
    aligned = am.aligned_punct_counts(ref, misplaced_comma)
    assert aligned[","] == (0, 1, 1)
    assert aligned["."] == (1, 1, 1)
    assert aligned["?"] == (1, 1, 1)
    assert aligned["!"] == (1, 1, 1)
    assert aligned["all"] == (3, 4, 4)

    itn_aligned = am.aligned_punct_counts(
        "Mr. Smith paid $3.50, right?",
        "mister smith paid three dollars fifty cents, right?",
    )
    assert itn_aligned[","] == (1, 1, 1)
    assert itn_aligned["?"] == (1, 1, 1)
    assert itn_aligned["."] == (0, 0, 0)

    scored = am.score_row(
        {"category": "questions", "wav": "/t/q.wav", "ref": "Können Sie 250 € zahlen?", "lang": "de"},
        {
            "wav": "/t/q.wav",
            "text": "können sie zweihundertfünfzig euro zahlen?",
            "eval_count": 1,
            "encoder_ms": 12.0,
            "total_ms": 15.0,
            "audio_s": 2.0,
            "duty_pct": 0.6,
        },
    )
    assert (scored["norm_sub"], scored["norm_del"], scored["norm_ins"]) == (0, 0, 0)
    assert scored["question_f1_pct"] == 100.0 and scored["aligned_punct_f1_pct"] == 100.0


# --- 2. Non-parametric paired statistical suite & power / calibration diagnostics --------------------------


def test_exact_sign_flip_matches_bruteforce_enumeration() -> None:
    diffs = np.array([-2.0, -1.0, 0.0, 0.5, -1.5, -3.0, 1.0, -0.5, -2.5], dtype=np.float64)
    nz = diffs[diffs != 0.0]
    obs = abs(float(np.sum(nz)))
    brute_extreme = sum(
        1
        for signs in itertools.product((-1.0, 1.0), repeat=len(nz))
        if abs(sum(s * v for s, v in zip(signs, nz, strict=True))) >= obs - 1e-12
    )
    brute_p = brute_extreme / float(1 << len(nz))
    res = st.paired_sign_flip_test(diffs)
    assert res["exact"] is True
    assert res["n_nonzero"] == len(nz)
    assert res["p_value"] == pytest.approx(brute_p, rel=0.0, abs=1e-15)


def test_paired_ratio_bootstrap_bca_and_cluster_design_effect() -> None:
    rng = np.random.default_rng(42)
    den = np.full(30, 20.0)
    err_a = rng.binomial(20, 0.12, size=30).astype(np.float64)
    err_b = np.maximum(0.0, err_a - rng.binomial(3, 0.65, size=30)).astype(np.float64)
    boot = st.paired_ratio_bootstrap(err_a, den, err_b, den, n_resamples=4000, seed=11)
    assert boot["delta"] < -2.0
    assert boot["ci_bca"][1] < 0.0
    assert boot["p_value"] < 0.01
    ni = st.tost_non_inferiority(boot, margin=0.50, higher_is_better=False)
    assert ni["passed"] is True

    clustered_err = np.array([3.0, 3.0] + [0.0] * 28, dtype=np.float64)
    mde_info = st.minimum_detectable_effect(clustered_err, den)
    assert mde_info["design_effect"] > 2.5
    assert mde_info["required_utterances"]["0.25"] > mde_info["required_utterances"]["1.00"]


def test_mcnemar_wilcoxon_fdr_and_calibration_aurc() -> None:
    mc = st.exact_mcnemar_test(
        [False, False, False, False, False, False, True, True],
        [True, True, True, True, True, True, True, True],
    )
    assert mc["candidate_only_pass"] == 6 and mc["baseline_only_pass"] == 0
    assert mc["mid_p_value"] < mc["exact_p_value"] <= 0.03125

    ut = st.paired_utterance_error_tests([3, 2, 4, 1, 2, 0, 3], [1, 0, 1, 0, 1, 0, 1])
    assert ut["candidate_better"] == 6 and ut["candidate_worse"] == 0 and ut["ties"] == 1
    assert ut["wilcoxon_p_value"] < 0.05 and ut["sign_test_p_value"] == pytest.approx(0.03125)

    pvals = [0.004, None, 0.021, 0.015, 0.40]
    bh = st.benjamini_hochberg_fdr(pvals)
    holm = st.holm_bonferroni(pvals)
    assert bh[1] is None and holm[1] is None
    assert bh[0] < bh[3] <= bh[2] < bh[4]
    assert holm[0] <= holm[3] <= holm[2] <= holm[4]

    confs = [0.99, 0.98, 0.96, 0.95, 0.93, 0.91, 0.89, 0.86, 0.45, 0.30] * 10
    hits = [True, True, True, True, True, True, True, True, False, False] * 10
    cal = st.calibration_diagnostics(confs, hits, target_risk=0.02)
    assert cal["e_aurc"] == pytest.approx(0.0, abs=1e-9)
    assert cal["recommended_fast_confidence"] == pytest.approx(0.86)
    assert cal["fast_commit_coverage_pct"] == pytest.approx(80.0)


def test_eval_compare_cli_and_gate(tmp_path: Path) -> None:
    items_a = []
    items_b = []
    for i in range(12):
        ref = "How fast does the model commit words?"
        hyp_a = "How fast does the model wait words."
        hyp_b = "How fast does the model commit words?"
        base_row_a = {
            "wav": f"/t/c_{i:02d}.wav", "text": hyp_a, "eval_count": 4, "encoder_ms": 40.0,
            "total_ms": 45.0, "audio_s": 2.5, "duty_pct": 1.6,
            "word_confs": [0.95] * 7, "word_lags_ms": [460.0 + 10.0 * i] * 7,
        }
        base_row_b = {
            "wav": f"/t/c_{i:02d}.wav", "text": hyp_b, "eval_count": 4, "encoder_ms": 32.0,
            "total_ms": 36.0, "audio_s": 2.5, "duty_pct": 1.3,
            "word_confs": [0.97] * 7, "word_lags_ms": [340.0 + 10.0 * i] * 7,
        }
        meta = {"id": f"c_{i:02d}", "category": "questions", "wav": f"/t/c_{i:02d}.wav", "ref": ref}
        items_a.append(am.score_row(meta, base_row_a))
        items_b.append(am.score_row(meta, base_row_b))

    pa_json = tmp_path / "base.json"
    pb_json = tmp_path / "cand.json"
    out_json = tmp_path / "cmp.json"
    pa_json.write_text(json.dumps({"parakeet-coreml:q4:live": am.summarize(items_a)}), encoding="utf-8")
    pb_json.write_text(json.dumps({"parakeet-coreml:q4:live": am.summarize(items_b)}), encoding="utf-8")

    rc = cli.main(
        [
            "eval", "compare", "--a", str(pa_json), "--b", str(pb_json),
            "--resamples", "1000", "--gate", "--json", str(out_json),
        ]
    )
    assert rc == 0
    rep = json.loads(out_json.read_text(encoding="utf-8"))
    assert rep["gate"]["passed"] is True
    assert rep["metrics"]["norm_wer_pct"]["delta"] < -10.0
    assert rep["metrics"]["question_f1_pct"]["estimate_b"] == 100.0
    assert rep["latency"]["mean_ms"]["delta"] == pytest.approx(-120.0)

    rc_fail = cli.main(["eval", "compare", "--a", str(pb_json), "--b", str(pa_json), "--resamples", "1000", "--gate"])
    assert rc_fail == 1


def test_eval_compare_preserves_non_eu_languages_and_rejects_dupes_and_ref_mismatch() -> None:
    from ane_weights.eval.compare import _refresh_item_metrics, compare_scored_items

    # Non-EU languages (pt, pl, tr, ar, ja, zh) must NOT be rewritten to "detect" / English ITN.
    tr_a = [{"id": "tr1", "category": "lang_tr", "language": "tr", "ref": "IŞIK İstanbul", "hyp": "ışık istanbul"}]
    tr_b = [{"id": "tr1", "category": "lang_tr", "language": "tr", "ref": "IŞIK İstanbul", "hyp": "ışık istanbul"}]
    cmp_tr = compare_scored_items(tr_a, tr_b, n_resamples=200)
    assert cmp_tr["metrics"]["norm_wer_pct"]["estimate_a"] == 0.0
    assert cmp_tr["metrics"]["open_asr_wer_pct"]["estimate_a"] == 0.0

    # Portuguese/Polish/Arabic/Japanese/Chinese keep their own orthography (numbers are not expanded to English).
    non_eu_a = [
        {"id": "pt1", "category": "pt", "lang": "pt", "ref": "São Paulo 100", "hyp": "São Paulo 100"},
        {"id": "pl1", "category": "pl", "lang": "pl", "ref": "Łódź 50", "hyp": "Łódź 50"},
        {"id": "ar1", "category": "ar", "lang": "ar", "ref": "مرحبا بالعالم", "hyp": "مرحبا بالعالم"},
        {"id": "ja1", "category": "ja", "lang": "ja", "ref": "東京 100", "hyp": "東京 100"},
        {"id": "zh1", "category": "zh", "lang": "zh", "ref": "北京 100", "hyp": "北京 100"},
    ]
    cmp_non_eu = compare_scored_items(non_eu_a, non_eu_a, n_resamples=200)
    assert cmp_non_eu["metrics"]["norm_wer_pct"]["estimate_a"] == 0.0
    # English ITN would have turned "100" into 2 words ("one hundred"); orthographic normalization keeps 1 token.
    assert sum(_refresh_item_metrics(it)["norm_ref_words"] for it in non_eu_a) == 11

    # Duplicate clip keys fail loudly.
    with pytest.raises(ValueError, match="Duplicate clip key"):
        compare_scored_items([tr_a[0], tr_a[0]], tr_b, n_resamples=200)

    # Ref-length mismatch on the same clip key fails loudly.
    bad_ref_b = [{"id": "tr1", "category": "lang_tr", "language": "tr", "ref": "IŞIK", "hyp": "ışık"}]
    with pytest.raises(ValueError, match="Reference length mismatch"):
        compare_scored_items(tr_a, bad_ref_b, n_resamples=200)


def test_eval_compare_unifies_onto_diacritic_preserving_score_row_and_reports_three_wers_with_n() -> None:
    from ane_weights.eval.compare import _refresh_item_metrics, compare_scored_items, format_comparison_markdown

    # Diacritic-preserving score_row(..., language=) catches German ß -> ss, keeps French l'école as 1 word,
    # catches Dutch één/coördinator, and never sends language="auto" through English ITN.
    items_a = [
        {
            "id": "de1",
            "category": "de",
            "language": "de",
            "ref": "Die Straße ist schön.",
            "hyp": "Die Strasse ist schön.",
        },
        {"id": "fr1", "category": "fr", "language": "fr", "ref": "L’école d’été", "hyp": "L’école d’été"},
        {"id": "nl1", "category": "nl", "lang": "nl", "ref": "Eén coördinator", "hyp": "Een coordinator"},
        {"id": "au1", "category": "auto", "language": "auto", "ref": "Mr. 5 Straße", "hyp": "mister five Strasse"},
    ]
    items_b = [
        {
            "id": "de1",
            "category": "de",
            "language": "de",
            "ref": "Die Straße ist schön.",
            "hyp": "Die Straße ist schön.",
        },
        {"id": "fr1", "category": "fr", "language": "fr", "ref": "L’école d’été", "hyp": "L’école d’été"},
        {"id": "nl1", "category": "nl", "lang": "nl", "ref": "Eén coördinator", "hyp": "Eén coördinator"},
        {"id": "au1", "category": "auto", "language": "auto", "ref": "Mr. 5 Straße", "hyp": "Mr. 5 Straße"},
    ]
    refreshed = [_refresh_item_metrics(it) for it in items_a]
    assert (refreshed[0]["norm_sub"], refreshed[0]["open_asr_sub"], refreshed[0]["norm_ref_words"]) == (1, 0, 4)
    assert refreshed[1]["norm_ref_words"] == 2
    assert (refreshed[2]["norm_sub"], refreshed[2]["open_asr_sub"], refreshed[2]["norm_ref_words"]) == (2, 0, 2)
    assert (refreshed[3]["norm_sub"], refreshed[3]["open_asr_sub"], refreshed[3]["norm_ref_words"]) == (3, 2, 3)

    cmp_rep = compare_scored_items(items_a, items_b, n_resamples=400)
    # All three WERs carry explicit reference-word count N (`ref_words`) at top level and per slice.
    for key, expected_n in (("raw_wer_pct", 11), ("norm_wer_pct", 11), ("open_asr_wer_pct", 13)):
        assert cmp_rep["metrics"][key]["ref_words"] == expected_n, key
    assert cmp_rep["metrics"]["norm_wer_pct"]["estimate_a"] == pytest.approx(100.0 * 6 / 11)
    assert cmp_rep["metrics"]["open_asr_wer_pct"]["estimate_a"] == pytest.approx(100.0 * 2 / 13)
    de_slice = next(s for s in cmp_rep["slices"] if s["slice"] == "de")
    assert (de_slice["ref_words"], de_slice["norm_ref_words"], de_slice["open_asr_ref_words"]) == (4, 4, 4)
    assert (de_slice["wer_a_pct"], de_slice["norm_wer_a_pct"], de_slice["open_asr_wer_a_pct"]) == (25.0, 25.0, 0.0)
    md = format_comparison_markdown(cmp_rep)
    assert "| Metric | N |" in md and "| 11 |" in md and "| 13 |" in md


def test_paired_ratio_bootstrap_bca_never_inverts_under_extreme_skew_and_pole_edge_cases() -> None:
    # Exact mathematical pole test: 1 - acc * (z0 + zq) <= 0 must saturate monotonically to p_max (acc > 0)
    # or p_min (acc < 0), NEVER falling back to raw q (which caused lo_prob > hi_prob CI inversion).
    for acc in (-0.25, -0.165, -0.05, 0.0, 0.05, 0.165, 0.25):
        for z0 in (-4.5, -3.5, -1.0, 0.0, 1.0, 3.5, 4.5):
            for alpha in (0.10, 0.05, 0.01, 0.001):
                p_lo, p_hi = st._bca_quantile_probs(z0, acc, alpha, n_boot=10000)
                assert 0.5 / 10000 <= p_lo <= p_hi <= 1.0 - 0.5 / 10000, (z0, acc, alpha, p_lo, p_hi)
            # Tighter alpha (smaller alpha => wider CI) must produce monotonically wider quantile probabilities.
            lo_05, hi_05 = st._bca_quantile_probs(z0, acc, 0.05, n_boot=10000)
            lo_01, hi_01 = st._bca_quantile_probs(z0, acc, 0.01, n_boot=10000)
            assert lo_01 <= lo_05 and hi_01 >= hi_05, (z0, acc)

    # End-to-end paired_ratio_bootstrap reproduction of BOTH positive-skew and negative-skew CI inversions:
    # 200 utterances where delta_hat = 0 is a strict global maximum of boot_delta (z0 ~ +3.89) and utterance 0
    # dominates the jackknife acceleration (acc ~ +0.165), crossing the BCa pole at alpha=0.01 / 0.005.
    n = 200
    t1 = np.full(n, -0.99 / (n - 1), dtype=np.float64)
    t1[0] = 0.99
    t2 = np.zeros(n, dtype=np.float64)
    t2[1:] = np.linspace(-0.01, 0.01, n - 1)
    nb = 1.0 + t1 + 0.99 * t2
    db = np.ones(n, dtype=np.float64)
    na = 1.0 + 0.49 * t2
    da = 1.0 - t1

    for alpha in (0.05, 0.01, 0.005):
        pos = st.paired_ratio_bootstrap(na, da, nb, db, alpha=alpha, n_resamples=10000, seed=42)
        neg = st.paired_ratio_bootstrap(nb, db, na, da, alpha=alpha, n_resamples=10000, seed=42)
        assert pos["ci_bca"][0] <= pos["ci_bca"][1], (alpha, pos["ci_bca"])
        assert neg["ci_bca"][0] <= neg["ci_bca"][1], (alpha, neg["ci_bca"])
        # Symmetry: swapping A and B negates delta and mirrors both percentile and BCa intervals.
        assert pos["delta"] == pytest.approx(-neg["delta"], abs=1e-12)
        assert pos["ci_bca"][0] == pytest.approx(-neg["ci_bca"][1], abs=1e-12)
        assert pos["ci_bca"][1] == pytest.approx(-neg["ci_bca"][0], abs=1e-12)


# --- 3. Corpus hygiene, question-mark health gate & live-frontier distillation ----------------------------


def test_builtin_corpora_zero_leakage_and_question_health_gate() -> None:
    tr, ev = ca.collect_builtin_splits()
    report = ca.audit_corpora(tr, ev, check_audio=False)
    assert report["passed"] is True
    assert report["leakage"]["exact_normalized_collisions"] == []
    assert report["leakage"]["high_ngram_overlaps"] == []
    assert report["eval_splits"]["eval_health_gates"]["terminal_punct"]["question_pct"] > 20.0

    verdict_ok = hg.evaluate_gate_metrics(
        clean_wer_by_lang={"en": 2.0, "de": 4.5},
        cafe_live_wer_pct=12.0,
        cafe_blank_blackouts=0,
        multipiece_missing_clauses=0,
        nonspeech_words=0,
        batch_rtf=0.004,
        question_recall_pct=100.0,
    )
    assert verdict_ok["passed"] is True and len(verdict_ok["gates"]) == 6
    verdict_fail = hg.evaluate_gate_metrics(
        clean_wer_by_lang={"en": 2.0},
        cafe_live_wer_pct=12.0,
        cafe_blank_blackouts=0,
        multipiece_missing_clauses=0,
        nonspeech_words=0,
        batch_rtf=0.004,
        question_recall_pct=33.3,
    )
    assert verdict_fail["passed"] is False and verdict_fail["gates"][5]["passed"] is False


def test_corpus_audit_catches_itn_disguised_leaks_and_waveform_defects(tmp_path: Path) -> None:
    clipped_wav = tmp_path / "clipped.wav"
    write_wav_f32(clipped_wav, np.ones(RATE, dtype=np.float32))
    tr_man = tmp_path / "train_manifest.json"
    ev_man = tmp_path / "eval_manifest.json"
    tr_man.write_text(
        json.dumps([{"id": "tr0", "lang": "de", "text": "Wir zahlen 250 € um 14:30 Uhr.", "wav": str(clipped_wav)}]),
        encoding="utf-8",
    )
    ev_man.write_text(
        json.dumps(
            [{"id": "ev0", "lang": "de", "ref": "Wir zahlen zweihundertfünfzig Euro um vierzehn Uhr dreißig."}]
        ),
        encoding="utf-8",
    )
    rc = cli.main(["corpus-audit", "--train-manifest", str(tr_man), "--eval-manifest", str(ev_man), "--strict"])
    assert rc == 1
    tr_entries = ca.load_manifest_entries(tr_man, "train")
    ev_entries = ca.load_manifest_entries(ev_man, "eval")
    rep = ca.audit_corpora({"train": tr_entries}, {"eval": ev_entries}, check_audio=True)
    assert len(rep["leakage"]["exact_normalized_collisions"]) == 1
    assert any(iss["issue"] == "digital_clipping" for iss in rep["train_splits"]["train"]["audio_issues"])


def test_live_frontier_condition_pair_and_collation_supervision_masks() -> None:
    rng = np.random.default_rng(99)
    t_s = np.arange(int(3.2 * RATE), dtype=np.float32) / RATE
    clean = (0.25 * np.sin(2.0 * np.pi * 220.0 * t_s)).astype(np.float32)
    student_win, full_teacher, valid_samp = ac.live_frontier_condition_pair(rng, clean)
    pad_samples = int(round(ac.LIVE_PAD_SIL_MS * RATE / 1000.0))
    assert student_win.size == valid_samp + pad_samples
    assert full_teacher.size == clean.size
    assert float(np.max(np.abs(student_win[-pad_samples:]))) == 0.0

    fake_target = {
        "sub_feat": np.zeros((15, SUB_CHANNELS * SUB_FREQ), dtype=np.float16),
        "t_len": 15,
        "supervise_t": 12,
        "is_live_frontier": True,
        "teacher_h23": np.ones((15, D_MODEL), dtype=np.float16),
        "step_t": np.array([0, 4, 8, 9, 11], dtype=np.int32),
        "pred_vecs": np.zeros((5, PRED_DIM), dtype=np.float16),
        "teacher_logits": np.zeros((5, VOCAB + 1 + len(DURATIONS)), dtype=np.float16),
    }
    batch = da._collate_target_batch([fake_target], bucket_step=16, frontier_loss_boost=2.5)
    vm = np.array(batch["valid_mask"])[0]
    hm = np.array(batch["h23_mask"])[0]
    sm = np.array(batch["step_mask"])[0]
    assert np.sum(vm[:15]) == 15.0 and vm[15] == 0.0
    assert np.all(hm[:9] == 1.0)
    assert np.all(hm[9:12] == pytest.approx(3.5))
    assert np.all(hm[12:] == 0.0)
    assert list(sm[:5]) == [1.0, 1.0, 1.0, 3.5, 3.5]
