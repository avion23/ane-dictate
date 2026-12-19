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
from ane_weights import statistics as st
from ane_weights.audio import write_wav_f32
from ane_weights.eval import health_gates as hg
from ane_weights.types import RATE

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

    de_itn_punct = am.aligned_punct_counts(
        "Können Sie 250 € zahlen?",
        "können sie zweihundertfünfzig euro zahlen?",
        lang="de",
    )
    assert de_itn_punct["?"] == (1, 1, 1) and de_itn_punct["all"] == (1, 1, 1)

    de_hyp_row = {
        "wav": "/t/q.wav",
        "text": "können sie heute bezahlen?",
        "eval_count": 1,
        "encoder_ms": 12.0,
        "total_ms": 15.0,
        "audio_s": 2.0,
        "duty_pct": 0.6,
    }
    scored_lang = am.score_row(
        {"category": "questions", "wav": "/t/q.wav", "ref": "Können Sie heute bezahlen?", "lang": "de"},
        de_hyp_row,
    )
    scored_language = am.score_row(
        {"category": "questions", "wav": "/t/q.wav", "ref": "Können Sie heute bezahlen?", "language": "de"},
        de_hyp_row,
    )
    assert {k: v for k, v in scored_lang.items() if k != "lang"} == scored_language
    assert (scored_lang["norm_sub"], scored_lang["norm_del"], scored_lang["norm_ins"]) == (0, 0, 0)
    assert scored_lang["question_f1_pct"] == 100.0 and scored_lang["aligned_punct_f1_pct"] == 100.0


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


def test_live_frontier_condition_pair() -> None:
    rng = np.random.default_rng(99)
    t_s = np.arange(int(3.2 * RATE), dtype=np.float32) / RATE
    clean = (0.25 * np.sin(2.0 * np.pi * 220.0 * t_s)).astype(np.float32)
    student_win, full_teacher, valid_samp = ac.live_frontier_condition_pair(rng, clean)
    pad_samples = int(round(ac.LIVE_PAD_SIL_MS * RATE / 1000.0))
    assert student_win.size == valid_samp + pad_samples
    assert full_teacher.size == clean.size
    assert float(np.max(np.abs(student_win[-pad_samples:]))) == 0.0


def test_audit_matches_calibration_manifest_and_hashes_silence_pcm(tmp_path: Path) -> None:
    from ane_weights.gptq import load_calibration_clips

    wav = tmp_path / 'silent.wav'
    write_wav_f32(wav, np.zeros(128))
    copy = tmp_path / 'copy.wav'
    copy.write_bytes(wav.read_bytes() + b'JUNK\x00\x00\x00\x00')
    manifest = tmp_path / 'train.json'
    manifest.write_text(json.dumps({'items': [{'audio': wav.name}, copy.name]}))
    assert len(load_calibration_clips(manifest)) == 2
    train = ca.load_manifest_entries(manifest, 'calib')
    ev = ca.CorpusEntry('eval', 'silence', '', wav_path=wav, allow_silence=True)
    report = ca.audit_corpora({'train': train}, {'eval': [ev]})
    assert not report['passed']
    assert len(report['leakage']['wav_sha256_collisions']) == 2


def test_an_exact_leak_cannot_hide_a_second_half_overlap() -> None:
    tr = ca.CorpusEntry('train', '1', 'please open this door')
    ev = ca.CorpusEntry('eval', '2', 'please open this door now')
    report = ca.audit_corpora({'train': [tr]}, {'eval': [tr, ev]}, check_audio=False)
    assert report['leakage']['high_ngram_overlaps'][0]['jaccard'] == .5


def test_health_rejects_missing_or_mispaired_rows_and_preserves_accents(monkeypatch: pytest.MonkeyPatch) -> None:
    from types import SimpleNamespace

    assert hg._word_error_pct(['I live in België.'], ['I live in Belgie.'], lang='nl') == 25
    for row in (None, dict(wav='x', mode='batch', text=''), dict(wav='a', mode='live', text=''),
                dict(wav='a', mode='batch')):
        proc = SimpleNamespace(returncode=0, stdout=json.dumps(row) if row else '')
        monkeypatch.setattr(hg.subprocess, 'run', lambda *a, result=proc, **kw: result)
        with pytest.raises((ValueError, RuntimeError)):
            hg._run_eval_stream_jsonl(Path('bin'), Path('model'), 'cohere-cpu', 'q8', 'batch', [Path('a')])


def test_quality_cannot_claim_significance_from_copies_of_one_source() -> None:
    from ane_weights.eval.quality import compare_to_baseline

    rows = [dict(category='clean', name=str(i), source_id='one', ref='abc', hyp='xyz') for i in range(6)]
    fixed = [dict(r, hyp='abc') for r in rows]
    result = compare_to_baseline({'cfg': rows}, {'cfg': {'items': fixed}})['cfg']['norm']
    assert not result['statistically_significant_95'] and result['sign_test_p_value'] == 1
    with pytest.raises(ValueError, match='reference'):
        compare_to_baseline({'cfg': rows}, {'cfg': {'items': [dict(r, ref='xyz') for r in fixed]}})


def test_health_probes_do_not_reward_self_babble_dropped_tail_or_stray_question(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    from types import SimpleNamespace

    voices = {lang: lang for lang in hg.GATE_MULTILINGUAL_SENTENCES}
    monkeypatch.setattr(hg.subprocess, 'run', lambda *a, **kw: SimpleNamespace(stdout=''))
    monkeypatch.setattr(hg.ml_eval, 'select_voices_by_language', lambda table: voices)
    clips = {}
    def synth(text, path, voice, rate_wpm):
        clips[path.stem] = np.full(2 * RATE, .01 * (len(clips) + 1), dtype=np.float32)
        return clips[path.stem]
    def mix(rng, dry, pool, **kwargs):
        for i in range(4):
            source = clips[f'en_clause_{i}']
            if np.any(dry == source[0]):
                assert all(x is not source for x in pool)
        return dry
    def run(binary, model, backend, precision, mode, paths):
        rows = []
        for path in paths:
            kind, *parts = path.stem.split('_')
            if kind == 'clean':
                text = hg.GATE_MULTILINGUAL_SENTENCES[parts[0]][int(parts[1])]
            elif kind == 'cafe':
                i = int(parts[-1])
                text = ' '.join(t for _, t in hg.GATE_EN_CLAUSES[i:i+2])
            elif kind == 'multipiece':
                text = ' '.join(t for _, t in hg.GATE_EN_CLAUSES)
            elif kind == 'nonspeech':
                text = 'phantom' if mode == 'live' else ''
            else:
                assert kind == 'question'
                text = 'What? It works.'
            rows.append(dict(text=text, total_ms=1, wall_ms=200))
        return rows
    monkeypatch.setattr(hg, 'synthesize_say', synth)
    monkeypatch.setattr(hg, 'cafe_babble_mix', mix)
    monkeypatch.setattr(hg, '_run_eval_stream_jsonl', run)
    gates = hg.run_live_health_gates(eval_stream_bin=tmp_path, model_dir=tmp_path)['gates']
    assert [g['passed'] for g in gates] == [True, True, False, False, False, False]
    assert gates[4]['metrics']['sticky_inf_events'] is None
    del voices['nl']
    with pytest.raises(ValueError, match='nl'):
        hg.run_live_health_gates(eval_stream_bin=tmp_path, model_dir=tmp_path)
    monkeypatch.setattr(
        hg,
        'audit_coreml_bundle_mil',
        lambda path: {'models_audited': ['encoder_t112.mlmodelc'], 'blob_records': 10, 'sticky_inf_count': None},
    )
    mil_res = hg._audit_coreml_bundle_mil(tmp_path, 'cohere-coreml', 'q8')
    assert mil_res['sticky_inf_count'] is None and mil_res['blob_records'] == 10


def test_held_out_manifest_roles_and_wrapped_prompt_overlap(tmp_path: Path) -> None:
    from ane_weights import gptq, tts_corpus

    wav = tmp_path / 'heldout.wav'
    write_wav_f32(wav, np.ones(512, dtype=np.float32) * .1)
    manifest = tmp_path / 'manifest.json'
    prompt = tts_corpus.TRAIN_PROMPTS[0][1]
    manifest.write_text(json.dumps({'clips': [{'split': 'eval', 'ref': prompt, 'wav': wav.name}]}))
    with pytest.raises(ValueError, match='eval'):
        gptq.load_calibration_clips(manifest)
    with pytest.raises(ValueError, match='overlap'):
        tts_corpus.verify_all_splits_disjoint(manifest)


def test_summary_lag_is_not_a_p90_sample_and_hash_aliases_must_agree() -> None:
    from ane_weights.eval.compare import compare_scored_items

    rows = [dict(id=str(i), ref='a', hyp='a', mean_commit_lag_ms=5, p90_commit_lag_ms=100) for i in range(2)]
    with pytest.raises(ValueError, match='word'):
        compare_scored_items(rows, rows, n_resamples=200)
    a = [dict(id=str(i), ref='a', hyp='a', wav_sha256='aaa') for i in range(2)]
    b = [dict(id=str(i), ref='a', hyp='a', audio_sha256='bbb') for i in range(2)]
    with pytest.raises(ValueError, match='Audio hash'):
        compare_scored_items(a, b, n_resamples=200)


def test_calibration_ucb_cap_no_silent_floor_and_bootstrap_int64_overflow_guard() -> None:
    # 1. Tight target_risk=0.005 must NOT be widened to silent 0.05 floor.
    confs = [0.99] * 80 + [0.20] * 20
    hits = [True] * 80 + [False] * 20
    tight = st.calibration_diagnostics(confs, hits, target_risk=0.005, confidence_level=0.95)
    assert tight["ucb_cap"] == pytest.approx(0.01)
    # With k=80, err=0, CP-95% UCB is ~0.03676 > 0.01 -> must NOT recommend 0.99.
    assert tight["recommended_fast_confidence"] is None
    explicit = st.calibration_diagnostics(confs, hits, target_risk=0.005, ucb_cap=0.05)
    assert explicit["recommended_fast_confidence"] == pytest.approx(0.99)
    with pytest.raises(ValueError, match="ucb_cap"):
        st.calibration_diagnostics(confs, hits, ucb_cap=1.5)

    # 2. Exact-int sums exceeding int64 (u_cnt * 2^52 > 2^63) must not wrap around.
    big = float(1 << 52)
    u_cnt = 600
    na = np.full(u_cnt, big, dtype=np.float64)
    da = np.full(u_cnt, big, dtype=np.float64)
    nb = np.full(u_cnt, big, dtype=np.float64)
    nb[: u_cnt // 2] = big - 1.0
    res_same = st.paired_ratio_bootstrap(na, da, nb, da, scale=100.0, n_resamples=200, seed=9)
    assert res_same["inference_available"] is True
    assert np.isfinite(res_same["delta"]) and res_same["delta"] < 0.0
    db = np.full(u_cnt, big + 1.0, dtype=np.float64)
    res_diff = st.paired_ratio_bootstrap(na, da, nb, db, scale=100.0, n_resamples=200, seed=9)
    assert res_diff["inference_available"] is True
    assert np.isfinite(res_diff["delta"])


def test_quality_active_rms_and_peak_scaling_no_hard_clip() -> None:
    from ane_weights.eval import quality

    rng = np.random.default_rng(123)
    t = np.arange(16000, dtype=np.float32) / 16000.0
    speech = (0.3 * np.sin(2.0 * np.pi * 220.0 * t)).astype(np.float32)
    pad = np.zeros(16000, dtype=np.float32)
    noisy_unpadded = quality.apply_snr_noise_dc(np.random.default_rng(7), speech, snr_db=12.0, dc=0.015)
    noisy_padded = quality.apply_snr_noise_dc(
        np.random.default_rng(7), np.concatenate([pad, speech, pad]), snr_db=12.0, dc=0.015
    )
    # Noise RMS on padded clip must reflect active speech RMS, not diluted total length.
    pad_rms_unpadded = float(np.std(noisy_unpadded - speech))
    pad_rms_padded = float(np.std(noisy_padded[:16000]))
    assert pad_rms_padded == pytest.approx(pad_rms_unpadded, rel=0.10)

    loud = (0.95 * np.sin(2.0 * np.pi * 300.0 * t)).astype(np.float32)
    noisy_loud = quality.apply_snr_noise_dc(rng, loud, snr_db=0.0, dc=0.05)
    assert float(np.max(np.abs(noisy_loud))) <= 0.98 + 1e-6
    # Scaling preserves waveform shape without flat-topping at exactly 0.98.
    assert int(np.sum(np.isclose(np.abs(noisy_loud), 0.98, atol=1e-6))) <= 2

    rev_loud = quality.apply_reverb(rng, loud, rt60=0.45)
    assert float(np.max(np.abs(rev_loud))) <= 0.98 + 1e-6
    assert int(np.sum(np.isclose(np.abs(rev_loud), 0.98, atol=1e-6))) <= 2


def test_paired_latency_vectorized_exact_equivalence_and_inverted_cdf() -> None:
    import math

    # Verify exact inverted_cdf index formula across lengths 1..1000.
    for n in range(1, 1001):
        arr = np.arange(n, dtype=np.float64)
        ref = int(np.quantile(arr, 0.90, method="inverted_cdf"))
        got = max(0, int(math.ceil(0.90 * n)) - 1)
        assert got == ref, f"n={n}: got={got}, ref={ref}"

    def _ref_p90(la, lb, n_resamples=300, seed=42):
        ca = [np.asarray(a, dtype=np.float64) for a in la]
        cb = [np.asarray(b, dtype=np.float64) for b in lb]
        u = len(ca)
        p90_a = float(np.quantile(np.concatenate(ca), 0.90, method="inverted_cdf"))
        p90_b = float(np.quantile(np.concatenate(cb), 0.90, method="inverted_cdf"))
        obs_abs = abs(p90_b - p90_a)
        tol = max(1e-12, 1e-11 * max(abs(p90_a), abs(p90_b), obs_abs))
        rng = np.random.default_rng(seed + 7)
        ds = np.empty(n_resamples, dtype=np.float64)
        for i in range(n_resamples):
            pk = rng.integers(0, u, size=u)
            qa = float(np.quantile(np.concatenate([ca[int(k)] for k in pk]), 0.90, method="inverted_cdf"))
            qb = float(np.quantile(np.concatenate([cb[int(k)] for k in pk]), 0.90, method="inverted_cdf"))
            ds[i] = qb - qa
        if obs_abs <= 1e-12:
            pv = 1.0
        elif u <= 12:
            half = 1 << (u - 1)
            ext = 0
            for mask in range(half):
                pa = [ca[0]]
                pb = [cb[0]]
                for c in range(1, u):
                    if (mask >> (c - 1)) & 1:
                        pa.append(cb[c])
                        pb.append(ca[c])
                    else:
                        pa.append(ca[c])
                        pb.append(cb[c])
                qa = float(np.quantile(np.concatenate(pa), 0.90, method="inverted_cdf"))
                qb = float(np.quantile(np.concatenate(pb), 0.90, method="inverted_cdf"))
                if abs(qb - qa) >= obs_abs - tol:
                    ext += 2
            pv = float(ext / float(1 << u))
        else:
            qp = max(2000, min(n_resamples, 10000))
            rng_p = np.random.default_rng(seed + 13)
            ext = 0
            for _ in range(qp):
                sw = rng_p.integers(0, 2, size=u)
                pa = [cb[c] if sw[c] else ca[c] for c in range(u)]
                pb = [ca[c] if sw[c] else cb[c] for c in range(u)]
                qa = float(np.quantile(np.concatenate(pa), 0.90, method="inverted_cdf"))
                qb = float(np.quantile(np.concatenate(pb), 0.90, method="inverted_cdf"))
                if abs(qb - qa) >= obs_abs - tol:
                    ext += 1
            pv = float((1 + ext) / (1 + qp))
        return p90_a, p90_b, np.sort(ds), pv

    rng = np.random.default_rng(7)
    cases = [
        (
            [rng.uniform(50.0, 300.0, size=10).tolist() for _ in range(16)],
            lambda a: (np.asarray(a) + rng.normal(-5.0, 15.0, size=10)).tolist(),
        ),
        (
            [rng.uniform(50.0, 300.0, size=int(rng.integers(3, 14))).tolist() for _ in range(16)],
            lambda a: (np.asarray(a) + rng.normal(-4.0, 12.0, size=len(a))).tolist(),
        ),
        (
            [rng.uniform(50.0, 300.0, size=6).tolist() for _ in range(6)],
            lambda a: (np.asarray(a) + rng.normal(-12.0, 10.0, size=6)).tolist(),
        ),
        (
            [rng.uniform(50.0, 300.0, size=int(rng.integers(2, 9))).tolist() for _ in range(6)],
            lambda a: (np.asarray(a) + rng.normal(-10.0, 8.0, size=len(a))).tolist(),
        ),
    ]
    for idx, (la, mk_b) in enumerate(cases):
        lb = [mk_b(a) for a in la]
        res = st.paired_latency_test(la, lb, n_resamples=300, seed=42 + idx)["p90_ms"]
        ra, rb, rds, rp = _ref_p90(la, lb, n_resamples=300, seed=42 + idx)
        assert res["estimate_a"] == pytest.approx(ra, abs=1e-12)
        assert res["estimate_b"] == pytest.approx(rb, abs=1e-12)
        assert np.array_equal(np.asarray(res["_boot_sorted"]), rds)
        assert res["p_value"] == pytest.approx(rp, abs=1e-15)


def test_compare_language_slice_fdr_and_paired_ece_bootstrap() -> None:
    from ane_weights.eval import compare as cmp_mod

    def _row(cid: str, lang: str, cat: str, ref: str, hyp: str, confs: list[float], hits: list[bool]) -> dict:
        return {
            "id": cid,
            "language": lang,
            "category": cat,
            "ref": ref,
            "hyp": hyp,
            "scored_word_confs": confs,
            "scored_word_hits": hits,
        }

    items_a = []
    items_b = []
    for i in range(6):
        en_ok = ("hello world today", "hello world today")
        de_ok = ("guten tag freund", "guten tag freund")
        hits = [True, True, True]
        items_a.append(_row(f"en_{i}", "en", "clean", *en_ok, [0.95, 0.9, 0.85], hits))
        items_b.append(_row(f"en_{i}", "en", "clean", *en_ok, [0.60, 0.60, 0.60], hits))
        items_a.append(_row(f"de_{i}", "de", "clean", *de_ok, [0.90, 0.90, 0.90], hits))
        items_b.append(_row(f"de_{i}", "de", "clean", *de_ok, [0.90, 0.90, 0.90], hits))

    rep = cmp_mod.compare_scored_items(items_a, items_b, n_resamples=300, seed=11, max_ece_regression=0.50)
    lang_slices = rep["language_slices"]
    assert {r["slice"] for r in lang_slices} == {"language:en", "language:de"}
    for r in lang_slices:
        assert 0.0 <= r["bh_q_value"] <= 1.0
        assert 0.0 <= r["holm_p_value"] <= 1.0
    ece_boot = rep["calibration"]["paired_ece_delta"]
    assert ece_boot is not None and ece_boot["inference_available"] is True
    assert ece_boot["delta"] > 0.0
    lo, hi = ece_boot["ci_percentile"]
    assert lo <= ece_boot["delta"] <= hi
    assert rep["gate"]["ece_gate"]["bootstrap"] == ece_boot
    md = cmp_mod.format_comparison_markdown(rep)
    assert "Language Slices with Benjamini-Hochberg FDR" in md
    assert "delta=" in md
