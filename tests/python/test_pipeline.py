"""Tests of the stage-gated fine-tuning pipeline: fitness, gates, stage order, rollback and its edges."""

from __future__ import annotations

import argparse
import dataclasses
import importlib.util
import json
import math
import mmap
import shutil
import struct
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from test_symmetries import _add_biases, _forward_synthetic_fastconformer, _make_synthetic_fastconformer

from ane_weights import calibration, cli, cma_es, distill_ane, pipeline
from ane_weights.audio import QUIET_SPEECH_RMS_DBFS, quiet_speech_copy, write_wav_f32
from ane_weights.calibration import resolve_manifest_wav
from ane_weights.gauges import (
    apply_residual_scale_gauge,
    balance_conv_bn_gauge,
    balance_mha_gauges,
    center_joint_softmax_nullspace,
    center_residual_nullspace,
)
from ane_weights.parakeet_ref import relative_positions_mlx
from ane_weights.pipeline import (
    GATE_CALIBRATION,
    GATE_POST_DISTILL,
    GATE_PRE_CANONICALIZE,
    STAGE_ORDER,
    Decision,
    DirtySourceError,
    EvalBackend,
    EvalBundle,
    EvalClip,
    EvalSubset,
    PipelineConfig,
    PipelineOps,
    StageFitness,
    decide,
    run_finetune_pipeline,
)
from ane_weights.policy import LN_UNGUARDED_TARGET_SUM_X2, LnGuard, default_cache_dir, default_model_dir, ln_is_guarded
from ane_weights.safetensors_io import COMPANION_FILES, load_safetensors_numpy, save_safetensors_numpy, sha256_file
from ane_weights.transforms import (
    ALGEBRAIC_GAUGE_ORDER,
    DEFAULT_SPEECH_VARIANCE,
    REGAUGE_ORDER,
    _orthonormal_speech_basis,
    apply_algebraic_gauges,
    apply_fix_pipeline,
    balance_joint_relu_gauge,
    cached_speech_wavs,
    recanonicalize_and_regauge,
    residual_gauge_report,
)
from ane_weights.types import (
    BLANK_ID,
    D_MODEL,
    FILLER_CANDIDATES,
    FILLER_WORDS,
    JOINT_DIM,
    KERNEL,
    LAYERS,
    OUTPUTS,
    PRED_DIM,
    SUB_CHANNELS,
    SUB_FREQ,
    VOCAB,
    BalanceMode,
    Command,
    TransformStepReport,
)

MODEL_DIR = Path.home() / "Library/Application Support/ane-dictate/parakeet"
STOCK_CHECKPOINT = MODEL_DIR / "model.stock.safetensors"


def _fit(**overrides: Any) -> StageFitness:
    base: dict[str, Any] = {
        "backend": EvalBackend.MLX,
        "ln_guard": LnGuard.ALL,
        "live_norm_wer_pct": 2.0,
        "batch_norm_wer_pct": 2.0,
        "quiet_norm_wer_pct": 4.0,
        "punct_f1": 90.0,
        "nonspeech_tokens": 0,
        "filler_words": 0,
        "mean_lag_s": None,
        "sticky_inf_count": 0,
        "max_ln_sum_x2": 1500.0,
        "max_folded_dw_l1": 12.0,
        "q8_outlier_matrices": 3,
        "median_abs_mean": 1e-4,
        "median_kurtosis": 3.5,
        "median_gini": 0.4,
        "tok_weight_mean": 0.0,
        "blank_bias": 1.74,
    }
    return StageFitness(**{**base, **overrides})


# --- fitness --------------------------------------------------------------------------------------------------


def test_fitness_formula_is_the_documented_one() -> None:
    f = _fit(
        live_norm_wer_pct=3.0, batch_norm_wer_pct=2.0, quiet_norm_wer_pct=6.0, punct_f1=85.0, nonspeech_tokens=2,
        filler_words=1, sticky_inf_count=0,
    )  # fmt: skip
    expected = 1.0 * 3.0 + 0.5 * 2.0 + 1.5 * 6.0 + 0.20 * 15.0 + 5.0 * 2 + 2.0 * 1
    assert f.composite_loss == pytest.approx(expected) == pytest.approx(28.0)
    assert f.fitness == pytest.approx(100.0 / 29.0)
    # The lag terms exist only when a lag was measured: nothing up to the 0.24 s perceptual floor, a slope of 0.75
    # from there (no dead zone below the budget) and 2.0 more above the 0.65 s budget, continuous at both knees.
    assert dataclasses.replace(f, mean_lag_s=0.24).composite_loss == pytest.approx(expected)
    assert dataclasses.replace(f, mean_lag_s=0.40).composite_loss == pytest.approx(expected + 0.75 * 0.16)
    assert dataclasses.replace(f, mean_lag_s=0.65).composite_loss == pytest.approx(expected + 0.75 * 0.41)
    assert dataclasses.replace(f, mean_lag_s=1.15).composite_loss == pytest.approx(expected + 0.75 * 0.91 + 2.0 * 0.5)
    # The regression the old [0, 0.65 s] dead zone scored as free: 384 ms -> 649 ms.
    before, after = (dataclasses.replace(f, mean_lag_s=lag).composite_loss for lag in (0.384, 0.649))
    assert after - before == pytest.approx(0.75 * 0.265) and after - before > 0.19
    assert (pipeline.LAG_PERCEPTUAL_FLOOR_S, pipeline.LOSS_W_LAG_SLOPE, pipeline.LAG_BUDGET_S, pipeline.LOSS_W_LAG) == (
        0.24, 0.75, 0.65, 2.0,
    )  # fmt: skip
    payload = f.to_dict()
    assert payload["fitness"] == f.fitness and payload["composite_loss"] == f.composite_loss
    assert payload["backend"] == "mlx" and payload["ln_guard"] == "all"
    json.dumps(payload, allow_nan=False)
    assert (
        "100 / (1 + composite_loss)" in pipeline.FITNESS_FORMULA
        and "1000.0 * sticky_inf_count" in pipeline.FITNESS_FORMULA
    )
    for term in (
        "0.35 * deletion_rate_pct",
        "0.75 * max(0, mean_lag_s - 0.24)",
        "2.0 * max(0, mean_lag_s - 0.65)",
        "1.5 * max(0, p90_lag_s - 0.85)",
        "0.75 * multilingual_norm_wer_pct",
        "0.5 * severe_noise_norm_wer_pct",
        "2.0 * max(0, ece - 0.05)",
    ):
        assert term in pipeline.FITNESS_FORMULA, term


def test_lag_loss_is_continuous_and_monotone_with_a_tail_knee() -> None:
    base = _fit()
    lags = np.linspace(0.0, 1.5, 301)
    losses = [dataclasses.replace(base, mean_lag_s=float(lag)).lag_loss for lag in lags]
    steps = np.diff(losses)
    assert losses[0] == 0.0 and np.all(steps >= 0.0)
    # No jump anywhere: a 5 ms step costs at most 5 ms times the steepest slope, 0.75 + 2.0.
    assert float(steps.max()) <= 0.005 * (0.75 + 2.0) + 1e-12
    assert np.all(steps[lags[1:] > 0.2401] > 0.0)  # strictly increasing above the floor: no zero-gradient zone
    assert base.lag_loss == 0.0  # no lag measured (MLX): no term

    # p90: only when measured, and only above its 0.85 s budget.
    timed = dataclasses.replace(base, mean_lag_s=0.40)
    assert dataclasses.replace(timed, p90_lag_s=0.85).composite_loss == pytest.approx(timed.composite_loss)
    assert dataclasses.replace(timed, p90_lag_s=0.62).composite_loss == pytest.approx(timed.composite_loss)
    tail = dataclasses.replace(timed, p90_lag_s=1.25)
    assert tail.composite_loss == pytest.approx(timed.composite_loss + 1.5 * 0.40)
    # A mean that holds while the tail degrades is no longer free.
    assert tail.fitness < timed.fitness
    assert (pipeline.LAG_P90_BUDGET_S, pipeline.LOSS_W_P90_LAG) == (0.85, 1.5)


def test_optional_fitness_axes_cost_only_when_measured() -> None:
    base = _fit()
    loss = base.composite_loss
    # Deletions cost more than the WER alone charges: "say less" is not a free way to trade insertions away.
    assert dataclasses.replace(base, deletion_rate_pct=2.0).composite_loss == pytest.approx(loss + 0.35 * 2.0)
    assert pipeline.LOSS_W_DELETION_RATE == 0.35
    assert dataclasses.replace(base, multilingual_norm_wer_pct=8.0).composite_loss == pytest.approx(loss + 0.75 * 8.0)
    assert dataclasses.replace(base, severe_noise_norm_wer_pct=12.0).composite_loss == pytest.approx(loss + 0.5 * 12.0)
    assert (pipeline.LOSS_W_MULTILINGUAL_WER, pipeline.LOSS_W_SEVERE_NOISE_WER) == (0.75, 0.50)
    # Calibration: free up to an ECE of 0.05, then 2.0 per unit.
    assert dataclasses.replace(base, ece=0.05).composite_loss == pytest.approx(loss)
    assert dataclasses.replace(base, ece=0.03).composite_loss == pytest.approx(loss)
    assert dataclasses.replace(base, ece=0.30).composite_loss == pytest.approx(loss + 2.0 * 0.25)
    # A measured axis at its best value costs nothing; an unmeasured one (None) is absent, not zero-filled.
    measured = dataclasses.replace(base, multilingual_norm_wer_pct=0.0, severe_noise_norm_wer_pct=0.0, ece=0.0)
    assert measured.composite_loss == pytest.approx(loss)
    # Padding waste is telemetry: recorded, never scored.
    padded = dataclasses.replace(base, padding_waste_pct=41.5)
    assert padded.composite_loss == loss and padded.to_dict()["padding_waste_pct"] == 41.5
    for field, worse in (
        ("deletion_rate_pct", 1.0), ("multilingual_norm_wer_pct", 1.0), ("severe_noise_norm_wer_pct", 1.0),
    ):  # fmt: skip
        better = dataclasses.replace(base, **{field: 0.5})
        assert dataclasses.replace(base, **{field: worse}).fitness < better.fitness, field

    # Denominators are part of the record, with the WER step one word makes on each.
    sized = dataclasses.replace(base, speech_ref_words=646, quiet_ref_words=143).to_dict()
    assert sized["one_word_quantum_pct"] == pytest.approx(100.0 / 646)
    assert sized["quiet_one_word_quantum_pct"] == pytest.approx(100.0 / 143)
    unsized = base.to_dict()
    assert unsized["one_word_quantum_pct"] is None and unsized["quiet_one_word_quantum_pct"] is None
    assert unsized["p90_lag_s"] is None and unsized["ece"] is None and unsized["deletion_rate_pct"] == 0.0
    json.dumps(sized, allow_nan=False)

    for field, bad in (
        ("p90_lag_s", -0.1), ("p90_lag_s", math.inf), ("deletion_rate_pct", -1.0), ("deletion_rate_pct", math.nan),
        ("multilingual_norm_wer_pct", -0.5), ("multilingual_norm_wer_pct", math.nan),
        ("severe_noise_norm_wer_pct", -2.0), ("severe_noise_norm_wer_pct", math.inf),
        ("ece", -0.01), ("ece", 1.01), ("ece", math.nan),
        ("padding_waste_pct", -1.0), ("padding_waste_pct", 100.5), ("padding_waste_pct", math.nan),
        ("speech_ref_words", -1), ("quiet_ref_words", -3),
    ):  # fmt: skip
        with pytest.raises(ValueError, match=field):
            _fit(**{field: bad})


def test_calibration_gate_guards_multilingual_and_severe_noise() -> None:
    assert GATE_CALIBRATION.forbid_multilingual_regression and GATE_CALIBRATION.forbid_severe_noise_regression
    assert GATE_POST_DISTILL.forbid_multilingual_regression and not pipeline.Gate().forbid_severe_noise_regression
    ref = _fit(multilingual_norm_wer_pct=9.0, severe_noise_norm_wer_pct=12.0)
    # English gets much better, German a little worse: a higher fitness, and still not a calibration to keep.
    traded = dataclasses.replace(ref, live_norm_wer_pct=0.5, multilingual_norm_wer_pct=9.5)
    assert traded.fitness > ref.fitness
    assert decide(GATE_CALIBRATION, traded, ref) == (Decision.ROLLED_BACK, "multilingual WER 9.000% -> 9.500%")
    noisy = dataclasses.replace(ref, live_norm_wer_pct=0.5, severe_noise_norm_wer_pct=12.4)
    assert noisy.fitness > ref.fitness
    assert decide(GATE_CALIBRATION, noisy, ref) == (Decision.ROLLED_BACK, "severe-noise WER 12.000% -> 12.400%")
    # Equal or better on both axes passes on its fitness.
    assert decide(GATE_CALIBRATION, dataclasses.replace(ref, live_norm_wer_pct=1.5), ref)[0] is Decision.KEPT
    both = dataclasses.replace(ref, multilingual_norm_wer_pct=8.0, severe_noise_norm_wer_pct=11.0)
    assert decide(GATE_CALIBRATION, both, ref)[0] is Decision.KEPT
    # Mismatched measured optional axes fail loudly rather than comparing different objective functions.
    unmeasured_ref = _fit()
    with pytest.raises(ValueError, match="different measured optional axes"):
        decide(GATE_CALIBRATION, _fit(live_norm_wer_pct=0.1, multilingual_norm_wer_pct=1.0), unmeasured_ref)
    with pytest.raises(ValueError, match="different measured optional axes"):
        decide(GATE_CALIBRATION, _fit(live_norm_wer_pct=1.5), ref)
    for axis, val in (
        ("mean_lag_s", 0.35),
        ("p90_lag_s", 0.50),
        ("multilingual_norm_wer_pct", 5.0),
        ("severe_noise_norm_wer_pct", 10.0),
        ("ece", 0.04),
    ):
        with pytest.raises(ValueError, match=axis):
            decide(GATE_POST_DISTILL, dataclasses.replace(unmeasured_ref, **{axis: val}), unmeasured_ref)
    # Gates without the flags judge such a candidate by fitness and loss alone.
    assert decide(GATE_POST_DISTILL, traded, ref) == (Decision.ROLLED_BACK, "multilingual WER 9.000% -> 9.500%")
    assert decide(pipeline.Gate(strict=True), traded, ref)[0] is Decision.KEPT
    assert decide(pipeline.Gate(strict=True, forbid_multilingual_regression=True), traded, ref)[0] is (
        Decision.ROLLED_BACK
    )
    assert decide(pipeline.Gate(strict=True, forbid_severe_noise_regression=True), traded, ref)[0] is Decision.KEPT


def test_fitness_is_bounded_and_strictly_monotone_in_every_error_term() -> None:
    perfect = _fit(live_norm_wer_pct=0.0, batch_norm_wer_pct=0.0, quiet_norm_wer_pct=0.0, punct_f1=100.0)
    assert perfect.composite_loss == 0.0 and perfect.fitness == 100.0
    base = _fit()
    worse = {
        "live_norm_wer_pct": 2.5,
        "batch_norm_wer_pct": 2.5,
        "quiet_norm_wer_pct": 4.5,
        "punct_f1": 80.0,
        "nonspeech_tokens": 1,
        "filler_words": 1,
        "sticky_inf_count": 1,
    }
    for field, value in worse.items():
        degraded = dataclasses.replace(base, **{field: value})
        assert degraded.composite_loss > base.composite_loss, field
        assert 0.0 < degraded.fitness < base.fitness <= 100.0, field
    # Quiet speech is weighted above live, live above batch; one non-speech token outweighs a point of any WER.
    step = {f: dataclasses.replace(base, **{f: getattr(base, f) + 1.0}).composite_loss - base.composite_loss
            for f in ("live_norm_wer_pct", "batch_norm_wer_pct", "quiet_norm_wer_pct")}  # fmt: skip
    assert step["quiet_norm_wer_pct"] > step["live_norm_wer_pct"] > step["batch_norm_wer_pct"] > 0.0
    assert dataclasses.replace(base, nonspeech_tokens=1).composite_loss - base.composite_loss > max(step.values())

    # A single sticky Inf outweighs a model that gets every word wrong and hallucinates on every clip.
    hopeless = _fit(
        live_norm_wer_pct=100.0, batch_norm_wer_pct=100.0, quiet_norm_wer_pct=100.0, punct_f1=0.0,
        nonspeech_tokens=40, filler_words=40,
    )  # fmt: skip
    sticky = dataclasses.replace(perfect, sticky_inf_count=1)
    assert sticky.fitness < hopeless.fitness and sticky.fitness < 0.1
    assert dataclasses.replace(sticky, sticky_inf_count=2).fitness < sticky.fitness

    for field, bad in (
        ("live_norm_wer_pct", math.nan), ("batch_norm_wer_pct", -1.0), ("quiet_norm_wer_pct", math.inf),
        ("punct_f1", 100.5), ("punct_f1", math.nan), ("nonspeech_tokens", -1), ("sticky_inf_count", -2),
        ("mean_lag_s", -0.1), ("mean_lag_s", math.nan),
    ):  # fmt: skip
        with pytest.raises(ValueError):
            _fit(**{field: bad})


def test_gates_accept_and_roll_back() -> None:
    ref = _fit()
    same = _fit()
    assert decide(GATE_PRE_CANONICALIZE, same, ref)[0] is Decision.KEPT  # equal fitness passes a tolerance gate
    slightly = _fit(live_norm_wer_pct=2.0 + 1e-9)
    assert ref.fitness - slightly.fitness < 1e-6 and decide(GATE_PRE_CANONICALIZE, slightly, ref)[0] is Decision.KEPT
    worse = _fit(live_norm_wer_pct=2.1)
    assert decide(GATE_PRE_CANONICALIZE, worse, ref)[0] is Decision.ROLLED_BACK
    # 0.05 fitness points of slack for the lossy steps, and not a hair more.
    drop = ref.fitness - worse.fitness
    assert 0.05 < drop
    small = _fit(live_norm_wer_pct=2.005)
    assert 0.0 < ref.fitness - small.fitness < 0.05
    assert decide(GATE_POST_DISTILL, small, ref)[0] is Decision.KEPT
    assert decide(GATE_POST_DISTILL, worse, ref)[0] is Decision.ROLLED_BACK
    # At a high loss 0.05 fitness points are many loss units; the lossy gates also cap the loss increase at 1.
    noisy = _fit(nonspeech_tokens=60)
    noisier = _fit(nonspeech_tokens=62)
    assert 0.0 < noisy.fitness - noisier.fitness < 0.05 and noisier.composite_loss - noisy.composite_loss == 10.0
    decision, reason = decide(GATE_POST_DISTILL, noisier, noisy)
    assert decision is Decision.ROLLED_BACK and "more than 1 worse" in reason
    assert decide(GATE_POST_DISTILL, _fit(nonspeech_tokens=60, live_norm_wer_pct=2.9), noisy)[0] is Decision.KEPT
    assert decide(pipeline.GATE_Q8_CLIP, noisier, noisy)[0] is Decision.ROLLED_BACK
    # A sticky Inf fails every gate, whatever the rest says.
    for gate in (GATE_PRE_CANONICALIZE, GATE_POST_DISTILL, GATE_CALIBRATION, pipeline.GATE_Q8_CLIP):
        decision, reason = decide(gate, _fit(live_norm_wer_pct=0.0, sticky_inf_count=1), ref)
        assert decision is Decision.ROLLED_BACK and "sticky_inf_count=1" in reason

    # Calibration: strictly better, silent on non-speech, and no worse on quiet speech.
    better = _fit(live_norm_wer_pct=1.5)
    assert decide(GATE_CALIBRATION, better, ref)[0] is Decision.KEPT
    assert decide(GATE_CALIBRATION, same, ref)[0] is Decision.ROLLED_BACK
    noisy_ref = _fit(nonspeech_tokens=3)
    still_noisy = _fit(nonspeech_tokens=1)
    assert still_noisy.fitness > noisy_ref.fitness
    # A checkpoint that is not silent yet may be repaired step by step, but never made noisier; a silent one
    # stays silent.
    assert decide(GATE_CALIBRATION, still_noisy, noisy_ref)[0] is Decision.KEPT
    assert decide(GATE_CALIBRATION, _fit(nonspeech_tokens=0), noisy_ref)[0] is Decision.KEPT
    louder = _fit(nonspeech_tokens=4, live_norm_wer_pct=0.0, batch_norm_wer_pct=0.0, quiet_norm_wer_pct=0.0)
    assert louder.fitness > noisy_ref.fitness
    assert decide(GATE_CALIBRATION, louder, noisy_ref) == (Decision.ROLLED_BACK, "nonspeech_tokens 3 -> 4")
    one_token = _fit(nonspeech_tokens=1, live_norm_wer_pct=0.0, batch_norm_wer_pct=0.0, quiet_norm_wer_pct=0.0)
    assert one_token.fitness > ref.fitness
    assert decide(GATE_CALIBRATION, one_token, ref) == (Decision.ROLLED_BACK, "nonspeech_tokens 0 -> 1")
    quiet_traded = _fit(live_norm_wer_pct=0.5, quiet_norm_wer_pct=4.2)
    assert quiet_traded.fitness > ref.fitness
    assert decide(GATE_CALIBRATION, quiet_traded, ref)[0] is Decision.ROLLED_BACK
    with pytest.raises(ValueError, match="eval-stream"):
        decide(GATE_POST_DISTILL, dataclasses.replace(same, backend=EvalBackend.EVAL_STREAM), ref)


# --- calibration score: language and deletion axis ------------------------------------------------------------


def test_calib_score_reports_deletion_rate_and_scores_in_the_clips_language() -> None:
    score = calibration.score_transcripts(["a b c d", "e f g h"], ["a b", "e f g h"], [0])
    assert score.deletions == 2 and score.deletion_rate_pct == 25.0 and score.one_word_quantum_pct == 12.5
    as_dict = score.to_dict()
    assert (as_dict["deletion_rate_pct"], as_dict["one_word_quantum_pct"]) == (25.0, 12.5)
    # "St." is "saint" in English and an abbreviation of its own in German.
    refs, hyps = ["St. Gallen ist schön"], ["Saint Gallen ist schön"]
    assert calibration.score_transcripts(refs, hyps, []).word_errors == 0
    assert calibration.score_transcripts(refs, hyps, [], languages=["en"]).word_errors == 0
    german = calibration.score_transcripts(refs, hyps, [], languages=["de"])
    assert (german.substitutions, german.ref_words) == (1, 4)
    assert calibration.score_transcripts(refs, ["St. Gallen ist schon"], [], languages=["de"]).substitutions == 1
    with pytest.raises(ValueError, match="1 references but 2 languages"):
        calibration.score_transcripts(refs, hyps, [], languages=["de", "en"])
    empty = calibration.CalibScore(
        clips=0, exact_clips=0, ref_words=0, substitutions=0, deletions=0, insertions=0, punct_ref=0, punct_hyp=0,
        punct_abs_diff=0, nonspeech_clips=0, nonspeech_tokens=0,
    )  # fmt: skip
    assert empty.one_word_quantum_pct is None and empty.deletion_rate_pct == 0.0


# --- distillation curriculum: temperature balancing and the cosine schedule -----------------------------------


def test_hierarchical_temperature_weights_follow_the_paper_equations() -> None:
    sizes = {"de": {"voxpopuli": 900.0, "mls": 100.0}, "lv": {"voxpopuli": 10.0}}
    alpha, beta = 0.5, 0.5
    weights = distill_ane.hierarchical_temperature_weights(sizes, alpha=alpha, beta=beta)
    assert list(weights) == [("de", "voxpopuli"), ("de", "mls"), ("lv", "voxpopuli")]
    # p_c = (n(c) / N_l)^alpha normalized within the language; p_l = (N_l / N_total)^beta normalized across.
    w_vox, w_mls = (900 / 1000) ** alpha, (100 / 1000) ** alpha
    w_de, w_lv = (1000 / 1010) ** beta, (10 / 1010) ** beta
    p_de, p_lv = w_de / (w_de + w_lv), w_lv / (w_de + w_lv)
    assert weights["de", "voxpopuli"] == pytest.approx(p_de * w_vox / (w_vox + w_mls))
    assert weights["de", "mls"] == pytest.approx(p_de * w_mls / (w_vox + w_mls))
    assert weights["lv", "voxpopuli"] == pytest.approx(p_lv)
    assert sum(weights.values()) == pytest.approx(1.0, abs=1e-12)
    # The small language and the small corpus are upsampled against their share of the hours, not past the big ones.
    assert 10 / 1010 < weights["lv", "voxpopuli"] < weights["de", "voxpopuli"]
    assert 100 / 1010 < weights["de", "mls"] < weights["de", "voxpopuli"]

    # Exponent 1 is sampling by size, exponent 0 uniform over languages and over the corpora of each.
    by_size = distill_ane.hierarchical_temperature_weights(sizes, alpha=1.0, beta=1.0)
    assert by_size == {key: pytest.approx(n / 1010) for key, n in (
        (("de", "voxpopuli"), 900), (("de", "mls"), 100), (("lv", "voxpopuli"), 10))}  # fmt: skip
    uniform = distill_ane.hierarchical_temperature_weights(sizes, alpha=0.0, beta=0.0)
    assert uniform == {("de", "voxpopuli"): 0.25, ("de", "mls"): 0.25, ("lv", "voxpopuli"): 0.5}
    # A lower temperature is monotonically closer to uniform.
    shares = [distill_ane.hierarchical_temperature_weights(sizes, alpha=a, beta=0.5)["de", "mls"]
              for a in (1.0, 0.5, 0.2, 0.0)]  # fmt: skip
    assert shares == sorted(shares)
    # The defaults are the fine-tuning temperatures of section 4.3.
    assert (distill_ane.CURRICULUM_ALPHA, distill_ane.CURRICULUM_BETA) == (0.2, 0.5)
    assert distill_ane.hierarchical_temperature_weights(sizes) == distill_ane.hierarchical_temperature_weights(
        sizes, alpha=0.2, beta=0.5
    )
    # One group with two strata, as the distillation uses it: (n_c / N)^0.2, normalized.
    strata = distill_ane.hierarchical_temperature_weights({"speech": {"clean": 64, "quiet": 24}})
    w_clean, w_quiet = (64 / 88) ** 0.2, (24 / 88) ** 0.2
    assert strata["speech", "quiet"] == pytest.approx(w_quiet / (w_clean + w_quiet))
    assert 24 / 88 < strata["speech", "quiet"] < 0.5 < strata["speech", "clean"] < 64 / 88
    # The result is scale-free: hours or clips give the same distribution.
    scaled = {g: {c: 3600.0 * n for c, n in corpora.items()} for g, corpora in sizes.items()}
    assert distill_ane.hierarchical_temperature_weights(scaled) == {
        key: pytest.approx(p) for key, p in distill_ane.hierarchical_temperature_weights(sizes).items()
    }

    for kwargs in ({"alpha": -0.1}, {"alpha": 1.1}, {"beta": -0.01}, {"beta": 2.0}, {"alpha": math.nan}):
        with pytest.raises(ValueError, match=next(iter(kwargs))):
            distill_ane.hierarchical_temperature_weights(sizes, **kwargs)
    with pytest.raises(ValueError, match="at least one group"):
        distill_ane.hierarchical_temperature_weights({})
    with pytest.raises(ValueError, match="no corpus"):
        distill_ane.hierarchical_temperature_weights({"de": {}})
    for bad in (0.0, -3.0, math.inf, math.nan):
        with pytest.raises(ValueError, match="'de'/'mls' must be finite and > 0"):
            distill_ane.hierarchical_temperature_weights({"de": {"voxpopuli": 1.0, "mls": bad}})


def test_cosine_curriculum_weights_move_from_start_to_target() -> None:
    cosine = distill_ane.cosine_curriculum_weights
    start = [0.7, 0.2, 0.1]
    assert np.allclose(cosine(start, 0, 100), start)
    assert np.allclose(cosine(start, 100, 100), [1 / 3] * 3)  # the default target is uniform, 1 / K
    assert np.allclose(cosine(start, 50, 100), (np.array(start) + 1 / 3) / 2)  # halfway at the midpoint
    assert np.allclose(cosine(start, 250, 100), [1 / 3] * 3) and np.allclose(cosine(start, -5, 100), start)
    # The factor is 0.5 * (1 + cos(pi * step / total)).
    for step in (0, 1, 13, 25, 77, 99, 100):
        factor = 0.5 * (1.0 + math.cos(math.pi * step / 100))
        assert np.allclose(cosine(start, step, 100), 1 / 3 + (np.array(start) - 1 / 3) * factor, atol=1e-15)
    path = np.array([cosine(start, step, 100) for step in range(101)])
    assert np.allclose(path.sum(axis=1), 1.0) and np.all(path >= 0.0)
    assert np.all(np.diff(path[:, 0]) <= 0.0) and np.all(np.diff(path[:, 2]) >= 0.0)  # monotone, no overshoot
    steps = np.abs(np.diff(path[:, 0]))
    assert steps[0] < steps[49] / 20 and steps[-1] < steps[49] / 20  # flat at both ends: no shock at step 0
    # An explicit target, and unnormalized weights (counts) on either side.
    target = [0.2, 0.3, 0.5]
    assert np.allclose(cosine(start, 100, 100, target_weights=target), target)
    assert np.allclose(cosine([70, 20, 10], 0, 10), start)
    assert np.allclose(cosine(start, 10, 10, target_weights=[2, 3, 5]), target)
    assert np.allclose(cosine(start, 0, 0), [1 / 3] * 3)  # a schedule of no steps is complete
    assert np.allclose(cosine([1 / 3] * 3, 37, 100), [1 / 3] * 3)  # already balanced: nothing moves

    with pytest.raises(ValueError, match="total_steps"):
        cosine(start, 0, -1)
    with pytest.raises(ValueError, match="3 start weights but 2 target weights"):
        cosine(start, 0, 10, target_weights=[0.5, 0.5])
    for bad in ([], [[0.5, 0.5]], [0.5, -0.1], [0.0, 0.0], [0.5, math.nan]):
        with pytest.raises(ValueError, match="start_weights"):
            cosine(bad, 0, 10)
    with pytest.raises(ValueError, match="target_weights"):
        cosine(start, 0, 10, target_weights=[0.0, 0.0, 0.0])


def test_stratified_epoch_indices_meet_the_quotas() -> None:
    ids = np.array([0] * 6 + [1] * 3)
    rng = np.random.default_rng(5)
    # In proportion to the strata, an epoch is every item exactly once.
    natural = distill_ane.stratified_epoch_indices(ids, [6 / 9, 3 / 9], rng)
    assert sorted(natural.tolist()) == list(range(9))
    # Uniform over the strata: the quiet third fills half the epoch, repeating a clip only after all were used.
    balanced = distill_ane.stratified_epoch_indices(ids, [0.5, 0.5], rng)
    assert len(balanced) == 9
    clean, quiet = balanced[ids[balanced] == 0], balanced[ids[balanced] == 1]
    assert (len(clean), len(quiet)) == (5, 4)  # 4.5 each: the largest remainder goes to the first stratum
    assert len(set(clean.tolist())) == 5 and set(quiet.tolist()) == {6, 7, 8}
    heavy = distill_ane.stratified_epoch_indices(ids, [0.0, 1.0], rng)
    assert np.all(ids[heavy] == 1) and np.all(np.bincount(heavy, minlength=9)[6:] == 3)
    # Deterministic in the generator; quotas follow the cosine schedule from epoch to epoch.
    a = distill_ane.stratified_epoch_indices(ids, [0.5, 0.5], np.random.default_rng(9))
    b = distill_ane.stratified_epoch_indices(ids, [0.5, 0.5], np.random.default_rng(9))
    assert np.array_equal(a, b)
    big = np.array([0] * 64 + [1] * 24)
    start = list(distill_ane.hierarchical_temperature_weights({"speech": {"clean": 64, "quiet": 24}}).values())
    quiet_counts = []
    for epoch in range(4):
        weights = distill_ane.cosine_curriculum_weights(start, epoch, 3)
        order = distill_ane.stratified_epoch_indices(big, weights, rng)
        assert len(order) == 88
        quiet_counts.append(int(np.sum(big[order] == 1)))
    assert quiet_counts == sorted(quiet_counts) and quiet_counts[0] == round(88 * start[1]) and quiet_counts[-1] == 44

    with pytest.raises(ValueError, match="no items"):
        distill_ane.stratified_epoch_indices(np.zeros(4, dtype=int), [0.5, 0.5], rng)
    with pytest.raises(ValueError, match=r"stratum ids must lie in \[0, 2\)"):
        distill_ane.stratified_epoch_indices(np.array([0, 2]), [0.5, 0.5], rng)
    with pytest.raises(ValueError, match="non-empty"):
        distill_ane.stratified_epoch_indices(np.array([], dtype=int), [1.0], rng)

    assert [c.value for c in distill_ane.Curriculum] == ["cosine", "none"]
    with pytest.raises(ValueError, match="'linear' is not a valid Curriculum"):
        distill_ane.distill_parakeet_ane_q4(Path("/nonexistent/src"), Path("/nonexistent/out"),
                                            corpus_dir=Path("/nonexistent/corpus"), curriculum="linear")  # fmt: skip
    parser = argparse.ArgumentParser()
    distill_ane.add_distill_arguments(parser)
    required = ["--src", "s", "--out", "o", "--corpus-dir", "c"]
    assert parser.parse_args(required).curriculum == "cosine"
    assert parser.parse_args([*required, "--curriculum", "none"]).curriculum == "none"


def test_epoch_batches_follow_the_curriculum_order() -> None:
    rng = np.random.default_rng(3)
    targets = []
    for t_len in (12, 20, 28, 36):
        targets.append(
            {
                "t_len": t_len,
                "sub_feat": np.full((t_len, 4), t_len, dtype=np.float16),
                "teacher_h23": np.zeros((t_len, 4), dtype=np.float16),
                "step_t": np.zeros(3, dtype=np.int32),
                "pred_vecs": np.zeros((3, 2), dtype=np.float16),
                "teacher_logits": np.zeros((3, 5), dtype=np.float16),
            }
        )

    def lengths(batches: list[dict[str, Any]]) -> list[int]:
        return sorted(int(v) for b in batches for v in np.array(b["valid_mask"]).sum(axis=1))

    assert lengths(distill_ane._make_epoch_batches(targets, 2, rng)) == [12, 20, 28, 36]
    order = np.array([3, 3, 0, 3])
    assert lengths(distill_ane._make_epoch_batches(targets, 2, rng, order=order)) == [12, 36, 36, 36]
    assert lengths(distill_ane._make_epoch_batches(targets, 1, rng, order=order)) == [12, 36, 36, 36]


# --- filler vocabulary ----------------------------------------------------------------------------------------

# Pieces the real parakeet-tdt-0.6b-v3 tokenizer.model produces for these words (recorded with sentencepiece).
_REAL_TOKENIZATION: dict[str, tuple[str, ...]] = {
    "year": ("▁ye", "ar"),
    "years": ("▁ye", "ars"),
    "Year": ("▁Ye", "ar"),
    "umbrella": ("▁um", "br", "ella"),
    "umpire": ("▁um", "pi", "re"),
    "error": ("▁er", "ror"),
    "erase": ("▁er", "ase"),
    "eric": ("▁er", "ic"),
    "thank": ("▁th", "ank"),
    "Thank": ("▁Th", "ank"),
    "you": ("▁you",),
    "okay": ("▁o", "kay"),
    "yeah": ("▁ye", "ah"),
    "many": ("▁man", "y"),
    "human": ("▁hum", "an"),
    "mm": ("▁m", "m"),
    "the": ("▁the",),
}
_REAL_HESITATIONS: dict[str, tuple[str, ...]] = {"uh": ("▁uh",), "hm": ("▁hm",), "ah": ("▁ah",), "oh": ("▁oh",)}
_NOT_IN_VOCAB = ("▁Yeah", "▁yeah", "▁Uh", "▁Mm", "▁hmm", "▁okay", "▁Thank", "▁thank")
_WORD_PREFIX_PIECES = (
    "▁ye",
    "▁Ye",
    "▁um",
    "▁Um",
    "▁er",
    "▁Er",
    "▁Th",
    "▁M",
    "▁m",
    "▁you",
    "ah",
    "m",
    "mm",
    "kay",
    "ank",
)


def test_filler_candidates_never_touch_ordinary_words() -> None:
    assert len(set(FILLER_CANDIDATES)) == len(FILLER_CANDIDATES)
    candidates = set(FILLER_CANDIDATES)
    assert not candidates & set(_NOT_IN_VOCAB)
    assert not candidates & set(_WORD_PREFIX_PIECES)
    for word, pieces in _REAL_TOKENIZATION.items():
        assert not candidates & set(pieces), f"a filler candidate is a piece of {word!r}"
    for word in ("year", "umbrella"):  # the two words the old list damaged through their first piece
        assert not any(word.startswith(c.lstrip("▁").lower()) for c in candidates if c.startswith("▁")), word
    # Every non-control candidate is a whole word (starts a word) and is itself a hesitation word.
    spoken = [c for c in FILLER_CANDIDATES if not c.startswith("<")]
    assert spoken and all(c.startswith("▁") and c[1:].lower() in FILLER_WORDS for c in spoken)
    for word, pieces in _REAL_HESITATIONS.items():
        assert word in FILLER_WORDS and set(pieces) <= candidates
    assert {"<unk>", "<|nospeech|>"} <= candidates
    assert not FILLER_WORDS & {"year", "umbrella", "you", "thank", "okay", "yeah", "the", "error"}


@pytest.mark.skipif(not (MODEL_DIR / "tokenizer.vocab").is_file(), reason="Real Parakeet tokenizer not present")
def test_filler_candidates_exist_in_the_real_vocabulary() -> None:
    lines = (MODEL_DIR / "tokenizer.vocab").read_bytes().decode("utf-8").split("\n")
    vocab = {line.split("\t", 1)[0] for line in lines if line}
    assert len(vocab) == VOCAB
    assert set(FILLER_CANDIDATES) <= vocab
    assert not vocab & set(_NOT_IN_VOCAB)  # what the old list asked for and the model never had
    if (MODEL_DIR / "tokenizer.model").is_file():
        if importlib.util.find_spec("sentencepiece") is None:
            return  # the recorded tokenization above stands; with sentencepiece installed it is re-derived here
        import sentencepiece as spm

        sp = spm.SentencePieceProcessor(model_file=str(MODEL_DIR / "tokenizer.model"))
        for word, pieces in {**_REAL_TOKENIZATION, **_REAL_HESITATIONS}.items():
            assert tuple(sp.encode(word, out_type=str)) == pieces, word


def test_count_filler_words_counts_only_the_excess_over_the_reference() -> None:
    assert pipeline.count_filler_words("the year of the umbrella", "the year of the umbrella") == 0
    assert pipeline.count_filler_words("the year", "Uh, the year, um... hmm.") == 3
    assert pipeline.count_filler_words("Oh, I see.", "Oh, I see.") == 0  # the speaker said it
    assert pipeline.count_filler_words("Oh, I see.", "Oh oh, I see. Uh.") == 2
    assert pipeline.count_filler_words("", "mm") == 1
    assert pipeline.count_filler_words("thank you", "yeah okay thank you") == 0  # words, not hesitations
    # "um" and "er" are words in German and Dutch, fillers elsewhere; the universal fillers leak in any language.
    german = "Er kommt um acht"
    assert pipeline.count_filler_words("kommt acht", german, language="de") == 0
    assert pipeline.count_filler_words("kommt acht", german, language="nl") == 0
    assert pipeline.count_filler_words("dia", "um dia", language="pt") == 0
    assert pipeline.count_filler_words("godt", "det er godt", language="da") == 0
    assert pipeline.count_filler_words("bra", "det er bra", language="sv") == 0
    assert pipeline.count_filler_words("kommt acht", german, language="en") == 2
    assert pipeline.count_filler_words("kommt acht", german) == 2
    assert pipeline.count_filler_words("Er kommt um acht", "Ähm, er kommt, äh, um acht, öh.", language="de") == 3
    assert pipeline.count_filler_words("la réunion", "Euh, la réunion, heu.", language="fr") == 2
    assert pipeline.count_filler_words("la réunion", "la réunion heu", language="es") == 0  # "heu" is French only
    # "mm" after a number is the unit, not a hum; dropped fillers do not shield "mm" from a preceding digit.
    assert pipeline.count_filler_words("a gap", "a 5 mm gap") == 0
    assert pipeline.count_filler_words("a gap", "a 5 uh mm gap") == 1
    assert pipeline.count_filler_words("a gap", "a mm gap") == 1
    # Cased uppercase abbreviations ("ER", "MM", "OH") are not fillers, whereas all-caps transcripts still count them.
    assert pipeline.count_filler_words("The ward was full", "The ER was full, MM, OH.") == 0
    assert pipeline.count_filler_words("The ward was full", "The ER was full, er, MM.") == 1
    assert pipeline.count_filler_words("THE WARD", "UH THE ER WARD") == 2


def _clip(subset: EvalSubset, ref: str, seconds: float = 0.1) -> EvalClip:
    return EvalClip(f"{subset.value}:{ref[:8]}", subset, np.zeros(int(16000 * seconds), dtype=np.float32), ref)


def test_score_bundle_transcripts_splits_subsets_and_pools_punctuation() -> None:
    clips = [
        _clip(EvalSubset.HUMAN, "MISTER QUILTER IS THE APOSTLE"),
        _clip(EvalSubset.TTS, "Inspect the scale vector, then export."),
        _clip(EvalSubset.QUIET, "Verify every input."),
        _clip(EvalSubset.NONSPEECH, ""),
        _clip(EvalSubset.NONSPEECH, ""),
    ]
    hyps = ["Mr. Quilter is the apostle.", "Inspect the scale vector then export.", "Verify um every output.", "", "uh"]
    out = pipeline.score_bundle_transcripts(clips, hyps, [0, 2])
    assert out["norm_wer_pct"] == 0.0  # title and case folded; the missing comma is not a word error
    assert out["quiet_norm_wer_pct"] == pytest.approx(100.0 * 2 / 3)  # one insertion, one substitution
    # Marks pooled over punctuated references only: TTS has ", ." vs ".", QUIET "." vs "."; LibriSpeech is left out.
    assert out["punct_f1"] == pytest.approx(100.0 * 2 * 2 / (3 + 2))
    assert out["nonspeech_tokens"] == 2 and out["filler_words"] == 2  # "um" on speech, "uh" on non-speech
    assert (out["speech_clips"], out["quiet_clips"], out["nonspeech_clips"]) == (2, 1, 2)
    assert (out["speech_ref_words"], out["quiet_ref_words"]) == (11, 3)
    assert out["deletion_rate_pct"] == 0.0 and out["multilingual_norm_wer_pct"] is None  # an all-English bundle
    # Dropping words is a deletion rate, over speech and quiet reference words together.
    short = ["Mr. Quilter is", "Inspect the scale vector", "", "", ""]
    dropped = pipeline.score_bundle_transcripts(clips, short, [0, 0])
    assert dropped["deletion_rate_pct"] == pytest.approx(100.0 * (2 + 2 + 3) / 14)
    # A German clip is scored by German rules: "um" and "er" are words, a dropped umlaut is an error, and its
    # WER is reported on its own axis as well.
    german = dataclasses.replace(_clip(EvalSubset.TTS, "Er prüft um acht die Tür."), language="de")
    mixed = [*clips, german]
    kept = pipeline.score_bundle_transcripts(mixed, [*hyps, "Er prüft um acht die Tür."], [0, 2])
    assert kept["filler_words"] == 2 and kept["multilingual_norm_wer_pct"] == 0.0
    flat = pipeline.score_bundle_transcripts(mixed, [*hyps, "Er pruft um acht die Tur."], [0, 2])
    assert flat["multilingual_norm_wer_pct"] == pytest.approx(100.0 * 2 / 6)
    assert flat["norm_wer_pct"] == pytest.approx(100.0 * 2 / 17) and flat["speech_ref_words"] == 17
    untagged = [*clips, _clip(EvalSubset.TTS, german.ref)]
    as_english = pipeline.score_bundle_transcripts(untagged, [*hyps, german.ref], [0, 2])
    assert as_english["filler_words"] == 2 and as_english["multilingual_norm_wer_pct"] is None  # in ref and hyp alike
    assert EvalClip("c", EvalSubset.TTS, np.zeros(16, dtype=np.float32), "ref").language == "en"
    unpunctuated = pipeline.score_bundle_transcripts(
        clips[:1] + [_clip(EvalSubset.QUIET, "hello")], ["x.", "hello"], []
    )
    assert unpunctuated["punct_f1"] == 100.0
    with pytest.raises(ValueError, match="hypotheses"):
        pipeline.score_bundle_transcripts(clips, hyps[:-1], [0, 2])
    with pytest.raises(ValueError, match="NONSPEECH"):
        pipeline.score_bundle_transcripts(clips, hyps, [0])
    with pytest.raises(ValueError, match="undefined"):
        pipeline.score_bundle_transcripts(clips[3:], ["", ""], [0, 0])

    stress = (np.zeros(160, dtype=np.float32),)
    with pytest.raises(ValueError, match="QUIET"):
        EvalBundle(clips=tuple(clips[:2]), stress=stress, audit_speech=())
    with pytest.raises(ValueError, match="empty reference"):
        EvalBundle(clips=(*clips[:3], _clip(EvalSubset.NONSPEECH, "words")), stress=stress, audit_speech=())
    with pytest.raises(ValueError, match="stress"):
        EvalBundle(clips=tuple(clips), stress=(), audit_speech=())
    bundle = EvalBundle(clips=tuple(clips), stress=stress, audit_speech=(clips[0].audio,))
    assert [c["category"] for c in bundle.audit_clips()] == ["stress", "speech"]


# --- transforms the pipeline is built from --------------------------------------------------------------------


def _mini_checkpoint(seed: int = 211) -> dict[str, np.ndarray]:
    """3-layer, 32-wide FastConformer with a full-size (OUTPUTS-row) joint output layer."""
    w = _make_synthetic_fastconformer(seed=seed, d_model=32, ff_dim=64, joint_dim=24)
    rng = np.random.default_rng(seed + 1)
    w["joint.joint_net.2.weight"] = (rng.normal(0.0, 0.1, size=(OUTPUTS, 24)) + 0.3).astype(np.float32)
    w["joint.joint_net.2.bias"] = (rng.normal(0.0, 0.1, size=(OUTPUTS,)) - 0.2).astype(np.float32)
    return w


def _log_probs(w: dict[str, np.ndarray], seed: int) -> tuple[np.ndarray, np.ndarray]:
    """Token and duration log-probabilities of the mini model: what greedy decoding reads."""
    rng = np.random.default_rng(seed)
    x_in = rng.normal(0.0, 2.0, size=(2, 10, 64)).astype(np.float32)
    x_pred = rng.normal(0.0, 1.0, size=(2, 24)).astype(np.float32)
    logits = _forward_synthetic_fastconformer(w, x_in, x_pred).astype(np.float64)

    def log_softmax(z: np.ndarray) -> np.ndarray:
        z = z - z.max(axis=-1, keepdims=True)
        return z - np.log(np.sum(np.exp(z), axis=-1, keepdims=True))

    return log_softmax(logits[..., : VOCAB + 1]), log_softmax(logits[..., VOCAB + 1 :])


def _max_log_prob_diff(a: dict[str, np.ndarray], b: dict[str, np.ndarray], seed: int = 5) -> float:
    (tok_a, dur_a), (tok_b, dur_b) = _log_probs(a, seed), _log_probs(b, seed)
    return max(float(np.max(np.abs(tok_a - tok_b))), float(np.max(np.abs(dur_a - dur_b))))


def test_algebraic_gauges_run_in_the_documented_order_and_preserve_the_function() -> None:
    orig = _mini_checkpoint()
    snapshot = {k: v.copy() for k, v in orig.items()}
    gauged, steps = apply_algebraic_gauges(orig)
    assert tuple(s.name for s in steps) == ALGEBRAIC_GAUGE_ORDER
    assert all(np.array_equal(orig[k], v) for k, v in snapshot.items())  # the input is never mutated
    # On bias-free checkpoints, key-zero and value-fold are exact no-ops; all remaining gauges move weights.
    for s in steps:
        if s.name in ("zero_attention_key_bias", "fold_attention_value_bias"):
            assert s.rel_l2_weight_delta == 0.0
        else:
            assert s.rel_l2_weight_delta > 0.0, s.name
    assert _max_log_prob_diff(orig, gauged) < 2e-4

    # With optional encoder biases present, every gauge in ALGEBRAIC_GAUGE_ORDER acts and preserves logits.
    biased = _mini_checkpoint(seed=213)
    _add_biases(biased)
    biased_gauged, biased_steps = apply_algebraic_gauges(biased)
    assert all(s.rel_l2_weight_delta > 0.0 for s in biased_steps)
    assert _max_log_prob_diff(biased, biased_gauged) < 2e-4

    # After one pass the joint ReLU gauge is exactly balanced and the head exactly centered, and stays so: the
    # second pass moves both by orders of magnitude less (what it moves is the row/column interplay of the MHA
    # and Pre-LN gauges, whose scales are clipped per pass).
    first = {s.name: s for s in steps}
    assert first["balance_joint_relu_gauge"].metrics["in_out_norm_ratio_after"] == pytest.approx(1.0, abs=1e-5)
    again, steps_again = apply_algebraic_gauges(gauged)
    second = {s.name: s for s in steps_again}
    assert second["balance_conv_bn_gauge"].rel_l2_weight_delta == 0.0
    assert second["center_joint_softmax_nullspace"].rel_l2_weight_delta < 1e-8
    for name in ("center_residual_nullspace", "balance_mha_gauges", "balance_joint_relu_gauge"):
        assert second[name].rel_l2_weight_delta < 1e-2 * first[name].rel_l2_weight_delta, name
    pre_ln = "balance_pre_ln_columns"
    assert second[pre_ln].rel_l2_weight_delta < 0.1 * first[pre_ln].rel_l2_weight_delta
    assert second["balance_joint_relu_gauge"].metrics["in_out_norm_ratio_before"] < 1.05
    assert _max_log_prob_diff(gauged, again) < 2e-4
    # The opposite order of the last two steps is not a canonical form: centering the head after balancing
    # against it leaves the joint gauge far from balanced.
    balanced_first, _ = balance_joint_relu_gauge(orig, mode=BalanceMode.L2)
    centered_after, _ = center_joint_softmax_nullspace(balanced_first)
    _, redo = balance_joint_relu_gauge(centered_after, mode=BalanceMode.L2)
    assert redo.metrics["in_out_norm_ratio_before"] > 1.5

    without, steps_without = apply_algebraic_gauges(orig, balance_pre_ln=False)
    assert [s.name for s in steps_without] == [n for n in ALGEBRAIC_GAUGE_ORDER if n != "balance_pre_ln_columns"]
    assert _max_log_prob_diff(orig, without) < 2e-4


def test_canonicalize_pre_distill_preset_is_lossless_and_keeps_canonicalize_ane(tmp_path: Path) -> None:
    orig = _mini_checkpoint(seed=223)
    src = tmp_path / "src"
    src_sha = save_safetensors_numpy(src / "model.safetensors", orig)

    manifest = apply_fix_pipeline(src, tmp_path / "pre", canonicalize_pre_distill=True)
    names = [s["name"] for s in manifest["steps"]]
    assert tuple(names) == ALGEBRAIC_GAUGE_ORDER and "optimize_q8_row_clipping" not in names
    by_name = {s["name"]: s for s in manifest["steps"]}
    assert by_name["balance_mha_gauges"]["metrics"]["mode"] == "l2"
    assert by_name["balance_joint_relu_gauge"]["metrics"]["mode"] == "l2"
    patched = load_safetensors_numpy(tmp_path / "pre" / "model.safetensors")
    in_memory, _ = apply_algebraic_gauges(orig)
    assert all(np.array_equal(patched[k], in_memory[k]) for k in orig)  # the preset is the in-memory sequence
    assert _max_log_prob_diff(orig, patched) < 2e-4
    assert sha256_file(src / "model.safetensors") == src_sha

    assert cli.main(["fix", "--model", str(src), "--out", str(tmp_path / "cli"), "--canonicalize-pre-distill"]) == 0
    assert sha256_file(tmp_path / "cli" / "model.safetensors") == manifest["output_sha256"]

    # The older preset is unchanged: four gauges, then the lossy clip, and no Pre-LN or softmax step.
    old = apply_fix_pipeline(src, tmp_path / "ane", canonicalize_ane=True)
    assert [s["name"] for s in old["steps"]] == [
        "center_residual_nullspace", "balance_conv_bn_gauge", "balance_mha_gauges", "balance_joint_relu_gauge",
        "optimize_q8_row_clipping",
    ]  # fmt: skip
    both = apply_fix_pipeline(src, tmp_path / "both", canonicalize_ane=True, canonicalize_pre_distill=True)
    assert [s["name"] for s in both["steps"]] == [*ALGEBRAIC_GAUGE_ORDER, "optimize_q8_row_clipping"]


def _consistent_ln_stats(
    orig: dict[str, np.ndarray],
    sums: tuple[float, ...],
    min_var: tuple[float, ...] = (0.0, 50.0, 50.0),
):
    """A residual "measurement" that scales exactly as the real one does under the residual gauge.

    Layer l's sum(x^2) is taken proportional to the squared norm of the tensor that writes its stream base
    (pre_encode.out for layer 0, norm_out of layer l - 1 otherwise), calibrated to `sums` on the centered
    `orig`: the weights the pipeline takes its first measurement on.
    """
    gauged, _ = balance_conv_bn_gauge(center_residual_nullspace(orig)[0])

    def base(w: dict[str, np.ndarray], layer: int) -> float:
        key = "encoder.pre_encode.out.bias" if layer == 0 else f"encoder.layers.{layer - 1}.norm_out.weight"
        return float(np.sum(w[key].astype(np.float64) ** 2))

    scale = [s / base(gauged, i) for i, s in enumerate(sums)]

    def measure(w: dict[str, np.ndarray]) -> tuple[list[float], list[float]]:
        return [scale[i] * base(w, i) for i in range(len(sums))], list(min_var)

    return measure


def test_recanonicalize_and_regauge_measures_the_gauged_weights() -> None:
    orig = _mini_checkpoint(seed=227)
    target = LN_UNGUARDED_TARGET_SUM_X2
    measure = _consistent_ln_stats(orig, (1e9, 4.0 * target, 0.5 * target))
    seen: list[dict[str, np.ndarray]] = []

    def spying(w: dict[str, np.ndarray]) -> tuple[list[float], list[float]]:
        seen.append(w)
        return measure(w)

    out, steps = recanonicalize_and_regauge(orig, spying, min_alpha_l0=0.05)
    assert tuple(s.name for s in steps) == REGAUGE_ORDER
    assert REGAUGE_ORDER[2] == "balance_residual_stream_gauge"
    assert tuple(n for n in REGAUGE_ORDER if n != "balance_residual_stream_gauge") == ALGEBRAIC_GAUGE_ORDER
    # The statistics were taken once: on the centered weights (what the residual gauge scales), and before the
    # attention gauge, which has to see linear_out as the residual gauge leaves it.
    assert len(seen) == 1
    centered, _ = balance_conv_bn_gauge(center_residual_nullspace(orig)[0])
    assert all(np.array_equal(seen[0][k], centered[k]) for k in centered)
    gauge = residual_gauge_report(steps).metrics
    alphas = gauge["alphas"]
    assert alphas[0] == 0.05 and alphas[1] == pytest.approx(0.5) and alphas[2] == 1.0
    assert gauge["layers_needing_ln_guard"] == [0]
    assert _max_log_prob_diff(orig, out) < 1e-2  # the mini model's LayerNorm epsilon is not negligible at 0.05

    # Why the residual gauge comes before the attention gauge: it multiplies linear_out by alpha, so a V/out
    # balance taken before it is off by 1 / alpha afterwards. In REGAUGE_ORDER the result is balanced: applying
    # the attention gauge once more moves nothing, while after "algebraic gauges, then residual scale" it does.
    by_name = {s.name: s for s in steps}
    _, mha_again = balance_mha_gauges(out, mode=BalanceMode.L2)
    assert mha_again.rel_l2_weight_delta < 0.05 * by_name["balance_mha_gauges"].rel_l2_weight_delta
    residual_last = apply_residual_scale_gauge(apply_algebraic_gauges(orig)[0], alphas)
    _, mha_broken = balance_mha_gauges(residual_last, mode=BalanceMode.L2)
    assert mha_broken.rel_l2_weight_delta > 10.0 * mha_again.rel_l2_weight_delta

    # Re-gauging the result: layers 1.. are at their target and stay; layer 0, still over the target because it
    # was clamped, would be scaled a second time (to 0.0035 of the source stream, far under the 0.05 floor)
    # unless the caller passes the floor relative to what is already applied.
    _, naive_steps = recanonicalize_and_regauge(out, measure, min_alpha_l0=0.05)
    naive = residual_gauge_report(naive_steps).metrics["alphas"]
    assert naive[0] == pytest.approx(math.sqrt(target / (1e9 * 0.05**2)), rel=1e-3) and naive[1:] == [1.0, 1.0]
    assert alphas[0] * naive[0] < 0.05
    floor = pipeline.relative_l0_floor(0.05, alphas[0])
    assert floor == 1.0
    _, kept_steps = recanonicalize_and_regauge(out, measure, min_alpha_l0=floor)
    assert residual_gauge_report(kept_steps).metrics["alphas"] == [1.0, 1.0, 1.0]
    assert pipeline.relative_l0_floor(0.05, 0.2) == pytest.approx(0.25)
    assert pipeline.relative_l0_floor(0.05, 0.01) == 1.0  # already below the floor: never scale down again
    for bad in ((0.0, 1.0), (0.05, 0.0), (1.5, 1.0), (0.05, 1.5)):
        with pytest.raises(ValueError):
            pipeline.relative_l0_floor(*bad)


def test_speech_basis_threshold_and_cached_speech_selection(tmp_path: Path) -> None:
    assert DEFAULT_SPEECH_VARIANCE == 0.992
    rng = np.random.default_rng(31)
    # Energy 100 : 1 : 0.5 over three orthogonal directions of a 16-dimensional space.
    h = np.zeros((300, 16))
    h[:, 0] = 10.0 * rng.choice([-1.0, 1.0], 300)
    h[:, 1] = 1.0 * rng.choice([-1.0, 1.0], 300)
    h[:, 2] = math.sqrt(0.5) * rng.choice([-1.0, 1.0], 300)
    v98, share98 = _orthonormal_speech_basis(h, rank=2, ambient_dim=16, variance_threshold=0.98)
    v992, share992 = _orthonormal_speech_basis(h, rank=2, ambient_dim=16)
    v_all, share_all = _orthonormal_speech_basis(h, rank=2, ambient_dim=16, variance_threshold=1.0)
    assert (v98.shape[1], v992.shape[1], v_all.shape[1]) == (1, 2, 3)
    assert share98 == pytest.approx(100 / 101.5, abs=1e-4) and share992 == pytest.approx(101 / 101.5, abs=1e-4)
    assert share_all == pytest.approx(1.0)
    assert 0.98 <= share98 < 0.992 <= share992
    capped, share_capped = _orthonormal_speech_basis(rng.normal(size=(50, 4)), rank=2, ambient_dim=4)
    assert capped.shape == (4, 2) and share_capped < 0.992  # the cap leaves `rank` directions for the noise
    for bad in (0.0, -0.1, 1.01):
        with pytest.raises(ValueError):
            _orthonormal_speech_basis(h, rank=2, ambient_dim=16, variance_threshold=bad)

    with pytest.raises(FileNotFoundError, match="manifest.json"):
        cached_speech_wavs(tmp_path / "empty")
    tone = (0.1 * np.sin(np.arange(1600) / 5.0)).astype(np.float32)
    for name in ("ls_01.wav", "ls_00.wav"):
        write_wav_f32(tmp_path / "librispeech_human" / name, tone)
    clips = tmp_path / "neural_tts_train" / "clips"
    conditions = ["clean", "noise_hvac", "reverb", "tail_breath"]
    entries = []
    for i in range(12):
        write_wav_f32(clips / f"train_{i:04d}.wav", tone)
        entries.append({"id": f"t{i}", "wav": f"/gone/train_{i:04d}.wav", "text": "x", "condition": conditions[i % 4]})
    with pytest.raises(FileNotFoundError, match="manifest.json"):
        cached_speech_wavs(tmp_path)
    (tmp_path / "neural_tts_train" / "manifest.json").write_text(json.dumps({"clips": entries}))
    picked = cached_speech_wavs(tmp_path)
    assert [p.name for p in picked[:2]] == ["ls_00.wav", "ls_01.wav"]
    assert [p.name for p in picked[2:]] == [f"train_{i:04d}.wav" for i in (0, 2, 4, 6, 8, 10)]  # clean and reverb only
    assert [p.name for p in cached_speech_wavs(tmp_path, max_human=1, max_kokoro=3)] == [
        "ls_00.wav", "train_0000.wav", "train_0004.wav", "train_0010.wav",
    ]  # fmt: skip
    assert cached_speech_wavs(tmp_path, max_human=0, max_kokoro=0) == []

    with pytest.raises(FileNotFoundError, match="No speech WAVs"):
        pipeline._collect_h23_activations(_mini_checkpoint(seed=99), [], speech_wavs=[])

    # A manifest that kept the absolute paths of the machine it was generated on still finds its clips.
    assert resolve_manifest_wav(tmp_path / "neural_tts_train", "/gone/train_0003.wav") == clips / "train_0003.wav"
    assert resolve_manifest_wav(tmp_path / "librispeech_human", "/gone/ls_00.wav").name == "ls_00.wav"
    assert resolve_manifest_wav(tmp_path, "sub/x.wav") == tmp_path / "sub" / "x.wav"
    assert resolve_manifest_wav(tmp_path, "/gone/absent.wav") == Path("/gone/absent.wav")
    existing = clips / "train_0001.wav"
    assert resolve_manifest_wav(tmp_path, existing) == existing


def test_quiet_copy_level_and_blank_bound() -> None:
    assert QUIET_SPEECH_RMS_DBFS == -52.0
    rng = np.random.default_rng(3)
    loud = (0.2 * rng.standard_normal(16000)).astype(np.float32)
    quiet = quiet_speech_copy(loud)
    rms = float(np.sqrt(np.mean(quiet.astype(np.float64) ** 2)))
    assert rms == pytest.approx(0.0025, rel=5e-3) and quiet.dtype == np.float32
    assert np.allclose(quiet / rms, loud / float(np.sqrt(np.mean(loud.astype(np.float64) ** 2))), atol=1e-4)
    assert not np.any(quiet_speech_copy(np.zeros(100, dtype=np.float32)))
    # <blank> may move by at most 0.15 logits: at most 1.16x in odds.
    assert cma_es.DEFAULT_MAX_ABS_BLANK == 0.15 and math.exp(cma_es.DEFAULT_MAX_ABS_BLANK) < 1.17
    assert cma_es.HeadParamSpace().max_abs_blank == 0.15
    with pytest.raises(ValueError, match="max_abs_blank"):
        PipelineConfig(src=Path("/a/m"), out=Path("/b/o"), skip_distill=True, max_abs_blank=0.4)


# --- the stage machine on a synthetic mini checkpoint ---------------------------------------------------------


class _Harness:
    """Scripted operations around the real gauges: fitness values are scripted, weight transforms are real."""

    def __init__(self, src_weights: dict[str, np.ndarray], fits: list[StageFitness], **options: Any) -> None:
        self.fits = list(fits)
        self.options = options
        self.calls: list[tuple[Any, ...]] = []
        self.evaluated: list[dict[str, np.ndarray]] = []
        self.last_fitness: StageFitness | None = None
        self.breath_input: dict[str, np.ndarray] | None = None
        self.measure = _consistent_ln_stats(src_weights, (1e9, 4.0 * LN_UNGUARDED_TARGET_SUM_X2, 3e3))

    def evaluate(self, weights: dict[str, np.ndarray], guard: LnGuard) -> StageFitness:
        self.calls.append(("evaluate", guard))
        self.evaluated.append(weights)
        fit = self.fits[min(len(self.evaluated) - 1, len(self.fits) - 1)]
        if fit is None:
            raise FloatingPointError("encoder produced non-finite enc_proj")
        out = dataclasses.replace(fit, ln_guard=guard)
        self.last_fitness = out
        return out

    def measure_ln(self, weights: dict[str, np.ndarray], ane_ln: LnGuard | None):
        self.calls.append(("measure_ln", ane_ln))
        return self.measure(weights)

    def distill(self, src: Path, out: Path, min_alpha_l0: float, guard: LnGuard) -> dict[str, Any]:
        self.calls.append(("distill", min_alpha_l0, guard))
        if self.options.get("distill_raises", False):
            raise FloatingPointError("Non-finite gradient norm at epoch 1 step 3")
        weights = load_safetensors_numpy(src / "model.safetensors")
        key = "encoder.layers.1.feed_forward1.linear1.weight"
        weights[key] = (weights[key] * np.float32(1.02)).astype(np.float32)  # "training"
        alphas = [max(min_alpha_l0, 0.5), 1.0, 0.9]
        save_safetensors_numpy(out / "model.safetensors", apply_residual_scale_gauge(weights, alphas))
        return {"alphas": alphas, "history": [], "lut_probe": {"dropped": True}}

    def suppress_breath(self, weights: dict[str, np.ndarray], guard: LnGuard):
        self.calls.append(("suppress_breath", guard))
        self.breath_input = weights
        out = dict(weights)
        changed: tuple[str, ...] = ()
        if self.options.get("breath_changes", True):
            out["joint.enc.weight"] = (weights["joint.enc.weight"] * np.float32(0.999)).astype(np.float32)
            changed = ("joint.enc.weight",)
        return out, TransformStepReport("suppress_breath_subspace", changed, 1e-3 if changed else 0.0,
                                        {"directions_suppressed": len(changed)})  # fmt: skip

    def refine_head(self, weights: dict[str, np.ndarray], guard: LnGuard):
        self.calls.append(("refine_head", guard))
        if self.options.get("head_raises", False):
            raise FileNotFoundError("head calibration needs the labelled clips of neural_tts_train/manifest.json")
        out = dict(weights)
        committed = self.options.get("head_committed", True)
        if committed:
            bias = weights["joint.joint_net.2.bias"].copy()
            bias[BLANK_ID] += 0.1
            out["joint.joint_net.2.bias"] = bias
        return out, {"committed": committed}

    def export(self, model_dir: Path, precision: str, guard: LnGuard) -> dict[str, Any]:
        self.calls.append(("export", precision, guard, sha256_file(model_dir / "model.safetensors")))
        cpu = self.options.get("cpu_ops", {}).get(precision, 0)
        if self.options.get("export_raises") == precision:
            raise RuntimeError(f"parakeet_coreml.py --precision {precision} failed: boom")
        stats = {"total_ops": 900, "ane_ops": 900 - cpu, "cpu_ops": cpu, "gpu_ops": 0}
        return {"encoder_t32": stats, "encoder_t112": dict(stats), "fast_ane": True, "ln_guard": guard.value}

    def evaluate_exported(self, model_dir: Path, precision: str):
        self.calls.append(("evaluate_exported", precision))
        if self.options.get("on_device_raises") == precision:
            raise RuntimeError(
                "eval-stream failed (1): parakeet-coreml missing coreml_q4"
            )
        if not self.options.get("on_device", False):
            return None
        base = self.last_fitness or self.fits[0]
        return dataclasses.replace(
            base, backend=EvalBackend.EVAL_STREAM, live_norm_wer_pct=2.5, mean_lag_s=0.7
        )

    def ops(self) -> PipelineOps:
        return PipelineOps(
            evaluate=self.evaluate, measure_ln=self.measure_ln, distill=self.distill,
            suppress_breath=self.suppress_breath, refine_head=self.refine_head, export=self.export,
            evaluate_exported=self.evaluate_exported,
        )  # fmt: skip


_HARNESS_OPTIONS = (
    "breath_changes", "head_committed", "cpu_ops", "export_raises", "on_device", "distill_raises", "head_raises",
    "on_device_raises",
)  # fmt: skip


def _mini_run(tmp_path: Path, fits: list[StageFitness | None], *, seed: int = 233, **kw: Any):
    weights = _mini_checkpoint(seed=seed)
    src = tmp_path / "src"
    save_safetensors_numpy(src / "model.safetensors", weights)
    (src / "tokenizer.vocab").write_text("x\n")
    options = {k: kw.pop(k) for k in _HARNESS_OPTIONS
               if k in kw}  # fmt: skip
    kw.setdefault("corpus_dir", tmp_path / "corpus")
    config = PipelineConfig(src=src, out=tmp_path / "out", expected_blank_bias=None, **kw)
    harness = _Harness(weights, fits, **options)
    return run_finetune_pipeline(config, harness.ops()), harness, weights


def _rows(report: pipeline.PipelineReport) -> list[tuple[str, str, str]]:
    return [(r.stage.value, r.step, r.decision.value) for r in report.results]


def test_pipeline_runs_stages_in_order_and_keeps_improvements(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert [s.value for s in STAGE_ORDER] == [
        "stock_baseline", "algebraic_pre_canonicalize", "ane_ste_distill", "post_distill_recanonicalize",
        "disfluency_and_head_calibration", "quantize_and_export_coreml",
    ]  # fmt: skip
    fits = [
        _fit(nonspeech_tokens=2),  # 0 baseline
        _fit(nonspeech_tokens=2),  # 1 gauges: same function
        _fit(nonspeech_tokens=2, live_norm_wer_pct=2.3),  # 2 as trained
        _fit(nonspeech_tokens=2, live_norm_wer_pct=1.8),  # 3 re-normalized: better than stage 1
        _fit(nonspeech_tokens=0, live_norm_wer_pct=1.8),  # 4a breath
        _fit(nonspeech_tokens=0, live_norm_wer_pct=1.7),  # 4b head
        _fit(nonspeech_tokens=0, live_norm_wer_pct=1.7),  # 5 clip (if anything is clipped)
    ]
    report, harness, source = _mini_run(tmp_path, fits, export_coreml=True, on_device=True)
    rows = _rows(report)
    clip_row = rows[6]
    assert rows[:6] == [
        ("stock_baseline", "measure", "BASELINE"),
        ("algebraic_pre_canonicalize", "gauges_and_residual_scale", "KEPT"),
        ("ane_ste_distill", "distill_as_trained", "MEASURED"),
        ("post_distill_recanonicalize", "gauges_and_residual_scale", "KEPT"),
        ("disfluency_and_head_calibration", "suppress_breath_subspace", "KEPT"),
        ("disfluency_and_head_calibration", "cma_es_head_refinement", "KEPT"),
    ]
    assert clip_row[:2] == ("quantize_and_export_coreml", "optimize_q8_row_clipping") and clip_row[2] in (
        "KEPT",
        "SKIPPED",
    )
    assert rows[7:] == [
        ("quantize_and_export_coreml", "export_q8", "MEASURED"),
        ("quantize_and_export_coreml", "export_q4", "MEASURED"),
    ]
    assert report.ok
    # Stage indices never go backwards, and the accepted fitness never drops by more than the gates allow.
    indices = [STAGE_ORDER.index(r.stage) for r in report.results]
    assert indices == sorted(indices)
    accepted = [r.accepted_fitness for r in report.results]
    assert all(b >= a - 0.05 for a, b in zip(accepted, accepted[1:], strict=False)) and accepted[-1] > accepted[0]

    # Order of the operations: baseline under the all-layer guard; statistics for stage 1 with the FP32
    # LayerNorm, for stage 3 with the deployed one; calibration after the encoder is final; exports last.
    names = [c[0] for c in harness.calls]
    assert names[:8] == ["evaluate", "measure_ln", "evaluate", "distill", "evaluate", "measure_ln", "evaluate",
                         "suppress_breath"]  # fmt: skip
    assert names.index("suppress_breath") < names.index("refine_head") < names.index("export")
    assert harness.calls[0] == ("evaluate", LnGuard.ALL)
    assert [c for c in harness.calls if c[0] == "measure_ln"] == [("measure_ln", None), ("measure_ln", LnGuard.L0_ONLY)]
    assert all(
        c[1] is LnGuard.L0_ONLY for c in harness.calls[2:] if c[0] in ("evaluate", "suppress_breath", "refine_head")
    )
    assert [c[:3] for c in harness.calls if c[0] == "export"] == [
        ("export", "q8", LnGuard.L0_ONLY), ("export", "q4", LnGuard.L0_ONLY),
    ]  # fmt: skip

    # Stage 1 ran the algebraic gauges in order and then the residual gauge, on statistics of the gauged weights.
    stage1 = report.results[1].details
    assert [s["name"] for s in stage1["steps"]] == list(REGAUGE_ORDER)
    assert stage1["residual"]["alphas"][0] == 0.05 and stage1["residual"]["alphas"][1] == pytest.approx(0.5)
    assert stage1["residual"]["recommended_ln_guard"] == "l0"
    # One absolute layer-0 floor for the whole run: the distillation is told not to scale layer 0 again, and
    # stage 3 does not either. Without that the three gauges would leave 0.05^3.
    assert ("distill", 1.0, LnGuard.L0_ONLY) in harness.calls
    assert report.final_alpha_l0 == pytest.approx(0.05) and report.final_ln_guard is LnGuard.L0_ONLY
    stage3 = report.results[3].details
    assert stage3["residual"]["alphas"][0] == 1.0
    assert stage3["raw_distill_fitness"] == pytest.approx(report.results[2].fitness.fitness)
    assert report.results[2].details["lut_probe"] == {"dropped": True}
    assert report.results[2].details["alphas"] == [1.0, 1.0, 0.9]

    # Both exports read the one final checkpoint, with the flags of the accepted LayerNorm policy.
    final = Path(report.final_checkpoint)
    final_sha = sha256_file(final / "model.safetensors")
    assert {c[3] for c in harness.calls if c[0] == "export"} == {final_sha}
    exports = report.results[7:]
    assert all(r.details["flags"] == ["--fast-ane", "--gptq", "--guard-l0-only"] for r in exports)
    assert all(r.fitness.backend is EvalBackend.EVAL_STREAM and r.fitness.mean_lag_s == 0.7 for r in exports)
    assert (final / "tokenizer.vocab").read_text() == "x\n"
    assert not (tmp_path / "out" / "_distill_init").exists() and not (tmp_path / "out" / "_distill_raw").exists()
    assert np.array_equal(load_safetensors_numpy(tmp_path / "src" / "model.safetensors")["joint.enc.weight"],
                          source["joint.enc.weight"])  # fmt: skip

    saved = json.loads((tmp_path / "out" / "pipeline_report.json").read_text(), parse_constant=pytest.fail)
    assert saved == json.loads(json.dumps(report.to_dict()))
    assert saved["ok"] and [r["stage_index"] for r in saved["results"]] == indices
    assert saved["fitness_formula"] == pipeline.FITNESS_FORMULA and saved["results"][0]["fitness"]["fitness"] > 0.0
    table = pipeline.format_summary_table(report)
    assert (
        table.count("\n| ") == len(report.results)
        and "| 5 | quantize_and_export_coreml | export_q4 | MEASURED |" in table
    )
    assert "[pipeline] 0 stock_baseline/measure: BASELINE" in capsys.readouterr().out


def test_pipeline_measures_the_stock_source_on_device_when_eval_stream_is_given(tmp_path: Path) -> None:
    fits = [_fit(nonspeech_tokens=2), _fit(nonspeech_tokens=2), _fit(nonspeech_tokens=0)]
    report, harness, _ = _mini_run(
        tmp_path, fits, skip_distill=True, export_coreml=True, on_device=True, eval_stream_bin=tmp_path / "eval-stream"
    )
    rows = _rows(report)
    assert rows[:2] == [("stock_baseline", "measure", "BASELINE"), ("stock_baseline", "export_q8", "BASELINE")]
    mlx_row, device_row = report.results[:2]
    assert mlx_row.fitness.backend is EvalBackend.MLX and device_row.fitness.backend is EvalBackend.EVAL_STREAM
    # The baseline measures and never decides: the accepted state is still the source's MLX fitness.
    assert device_row.accepted_fitness == mlx_row.accepted_fitness == mlx_row.fitness.fitness
    assert device_row.details["flags"] == ["--fast-ane", "--gptq"]
    assert "encoder_t32" in device_row.details["plan_report"]

    # The source is exported first, under the all-layer guard, from a copy that is removed again; the stage 5
    # exports read the final checkpoint.
    exports = [c for c in harness.calls if c[0] == "export"]
    assert [c[1:3] for c in exports][0] == ("q8", LnGuard.ALL) and len(exports) == 3
    final_sha = sha256_file(Path(report.final_checkpoint) / "model.safetensors")
    assert exports[0][3] != final_sha and {c[3] for c in exports[1:]} == {final_sha}
    assert harness.calls.index(exports[0]) < [c[0] for c in harness.calls].index("measure_ln")
    assert not (tmp_path / "out" / "_stock_baseline").exists()

    on_device = pipeline.on_device_fitness(report)
    assert list(on_device) == ["stock export_q8", "final export_q8", "final export_q4"]
    assert on_device["stock export_q8"] == device_row.fitness.fitness
    table = pipeline.format_summary_table(report)
    assert "| 0 | stock_baseline | export_q8 | BASELINE |" in table
    assert table.splitlines()[-1].startswith("on-device fitness (eval-stream): stock export_q8 ")


def test_pipeline_without_eval_stream_has_no_on_device_baseline_and_a_failed_one_fails_the_run(tmp_path: Path) -> None:
    fits = [_fit(nonspeech_tokens=2)]
    report, harness, _ = _mini_run(tmp_path / "plain", fits, skip_distill=True, export_coreml=True)
    assert [r.step for r in report.results if r.stage is pipeline.Stage.STOCK_BASELINE] == ["measure"]
    assert pipeline.on_device_fitness(report) == {}
    assert "on-device fitness" not in pipeline.format_summary_table(report)

    report, harness, _ = _mini_run(
        tmp_path / "failing", fits, skip_distill=True, export_coreml=True, on_device=True, export_raises="q8",
        eval_stream_bin=tmp_path / "eval-stream",
    )  # fmt: skip
    assert _rows(report)[1] == ("stock_baseline", "export_q8", "FAILED")
    assert "--precision q8 failed" in report.results[1].reason and not report.ok
    assert not (tmp_path / "failing" / "out" / "_stock_baseline").exists()
    # The run goes on: the q4 export of the final checkpoint is still measured.
    assert ("quantize_and_export_coreml", "export_q4", "MEASURED") in _rows(report)
    assert list(pipeline.on_device_fitness(report)) == ["final export_q4"]


def test_pipeline_rolls_distillation_back_to_the_stage_1_checkpoint(tmp_path: Path) -> None:
    fits = [
        _fit(),  # 0
        _fit(),  # 1 kept
        _fit(live_norm_wer_pct=2.4),  # 2 as trained
        _fit(live_norm_wer_pct=2.2),  # 3: 0.19 fitness points under stage 1, more than the 0.05 allowed
        _fit(live_norm_wer_pct=1.9),  # 4a
        _fit(live_norm_wer_pct=1.8),  # 4b
    ]
    report, harness, _ = _mini_run(tmp_path, fits)
    assert _rows(report) == [
        ("stock_baseline", "measure", "BASELINE"),
        ("algebraic_pre_canonicalize", "gauges_and_residual_scale", "KEPT"),
        ("ane_ste_distill", "distill_as_trained", "MEASURED"),
        ("post_distill_recanonicalize", "gauges_and_residual_scale", "ROLLED_BACK"),
        ("disfluency_and_head_calibration", "suppress_breath_subspace", "KEPT"),
        ("disfluency_and_head_calibration", "cma_es_head_refinement", "KEPT"),
        ("quantize_and_export_coreml", "skipped", "SKIPPED"),
    ]
    rolled = report.results[3]
    assert "below the tolerance of 0.05" in rolled.reason and rolled.fitness.fitness < report.results[1].fitness.fitness
    assert rolled.accepted_fitness == report.results[1].fitness.fitness  # the accepted fitness is stage 1's again
    # The next stage starts from exactly the stage-1 weights: the object that was measured there, untouched.
    stage1_weights, stage3_candidate = harness.evaluated[1], harness.evaluated[3]
    assert harness.breath_input is stage1_weights
    assert not np.array_equal(stage3_candidate["encoder.layers.1.feed_forward1.linear1.weight"],
                              stage1_weights["encoder.layers.1.feed_forward1.linear1.weight"])  # fmt: skip
    assert report.final_alpha_l0 == pytest.approx(0.05)  # stage 1's layer-0 scale, not the distilled one's
    # The final checkpoint is stage 1 plus the two calibrations; nothing of the distillation is in it.
    final = load_safetensors_numpy(Path(report.final_checkpoint) / "model.safetensors")
    key = "encoder.layers.1.feed_forward1.linear1.weight"
    assert np.array_equal(final[key], stage1_weights[key])
    assert np.array_equal(final["joint.enc.weight"], (stage1_weights["joint.enc.weight"] * np.float32(0.999)))
    assert final["joint.joint_net.2.bias"][BLANK_ID] == np.float32(
        stage1_weights["joint.joint_net.2.bias"][BLANK_ID] + 0.1
    )

    # A stage-3 result within the tolerance is kept even though it is not an improvement.
    fits[3] = _fit(live_norm_wer_pct=2.004)
    kept, _, _ = _mini_run(tmp_path / "second", fits)
    assert (
        kept.results[3].decision is Decision.KEPT and kept.results[3].fitness.fitness < kept.results[1].fitness.fitness
    )

    # A stage-3 result that only the accumulator check rejects is measured again with the guard on every layer,
    # and accepted with that policy: the same weights, a different LayerNorm graph.
    fits[3:4] = [_fit(live_norm_wer_pct=1.9, sticky_inf_count=2), _fit(live_norm_wer_pct=1.9)]
    guarded, harness_g, _ = _mini_run(tmp_path / "guarded", fits, export_coreml=True)
    assert _rows(guarded)[3:5] == [
        ("post_distill_recanonicalize", "gauges_and_residual_scale", "ROLLED_BACK"),
        ("post_distill_recanonicalize", "all_layer_guard", "KEPT"),
    ]
    assert harness_g.evaluated[4] is harness_g.evaluated[3] and guarded.final_ln_guard is LnGuard.ALL
    assert harness_g.calls[6:8] == [("evaluate", LnGuard.L0_ONLY), ("evaluate", LnGuard.ALL)]
    assert all(c[1] is LnGuard.ALL for c in harness_g.calls if c[0] in ("suppress_breath", "refine_head"))
    assert [c[2] for c in harness_g.calls if c[0] == "export"] == [LnGuard.ALL, LnGuard.ALL]
    fits[3:5] = [_fit(live_norm_wer_pct=2.004)]

    # A distilled checkpoint that cannot be evaluated is a failure of the run, and nothing of it is accepted.
    fits[2] = None
    broken, harness_b, _ = _mini_run(tmp_path / "third", fits)
    assert _rows(broken)[2:4] == [
        ("ane_ste_distill", "distill_as_trained", "FAILED"),
        ("post_distill_recanonicalize", "skipped", "SKIPPED"),
    ]
    assert not broken.ok and harness_b.breath_input is harness_b.evaluated[1]

    # So is a distillation that raises, or a calibration step without its corpus: recorded, the run goes on from
    # the accepted checkpoint, the intermediate directories are gone, and the report says the run failed.
    crashed, harness_c, _ = _mini_run(tmp_path / "fourth", fits[:2], distill_raises=True, head_raises=True)
    assert _rows(crashed) == [
        ("stock_baseline", "measure", "BASELINE"),
        ("algebraic_pre_canonicalize", "gauges_and_residual_scale", "KEPT"),
        ("ane_ste_distill", "distill_as_trained", "FAILED"),
        ("post_distill_recanonicalize", "skipped", "SKIPPED"),
        ("disfluency_and_head_calibration", "suppress_breath_subspace", "ROLLED_BACK"),
        ("disfluency_and_head_calibration", "cma_es_head_refinement", "FAILED"),
        ("quantize_and_export_coreml", "skipped", "SKIPPED"),
    ]
    assert "Non-finite gradient" in crashed.results[2].reason and "neural_tts_train" in crashed.results[5].reason
    assert not crashed.ok and harness_c.breath_input is harness_c.evaluated[1]
    assert sorted(p.name for p in (tmp_path / "fourth" / "out").iterdir()) == ["final", "pipeline_report.json"]


def test_pipeline_rollback_of_stage_1_keeps_the_all_layer_guard(tmp_path: Path) -> None:
    fits = [
        _fit(nonspeech_tokens=1),  # 0
        _fit(nonspeech_tokens=1, sticky_inf_count=4),  # 1: the scaled graph overflows -> rolled back
        _fit(nonspeech_tokens=1),  # 1: the exact gauges alone, guard on all layers -> kept
        # 4a: a better score, but noisier -> rolled back
        _fit(nonspeech_tokens=2, live_norm_wer_pct=0.0, batch_norm_wer_pct=0.0, quiet_norm_wer_pct=0.0, punct_f1=100.0),
        _fit(nonspeech_tokens=1),  # 5 clip, if anything is clipped
    ]
    assert fits[3].fitness > fits[2].fitness
    report, harness, source = _mini_run(
        tmp_path, fits, skip_distill=True, corpus_dir=None, export_coreml=True, head_committed=False,
        cpu_ops={"q4": 3},
    )  # fmt: skip
    rows = _rows(report)
    assert rows[:7] == [
        ("stock_baseline", "measure", "BASELINE"),
        ("algebraic_pre_canonicalize", "gauges_and_residual_scale", "ROLLED_BACK"),
        ("algebraic_pre_canonicalize", "algebraic_gauges_only", "KEPT"),
        ("ane_ste_distill", "skipped", "SKIPPED"),
        ("post_distill_recanonicalize", "skipped", "SKIPPED"),
        ("disfluency_and_head_calibration", "suppress_breath_subspace", "ROLLED_BACK"),
        ("disfluency_and_head_calibration", "cma_es_head_refinement", "ROLLED_BACK"),
    ]
    assert report.results[1].reason == "sticky_inf_count=4"
    assert report.results[5].reason == "nonspeech_tokens 1 -> 2"
    assert report.results[6].fitness is None  # a refinement its own validation rejected is not even measured
    assert not any(c[0] == "distill" for c in harness.calls)
    # The residual scale was not accepted: the state is the exactly gauged source, deployed with the guard on
    # every layer, never scaled. The fallback needs no measurement of the stream.
    assert [s["name"] for s in report.results[2].details["steps"]] == list(ALGEBRAIC_GAUGE_ORDER)
    assert [c for c in harness.calls[:4]] == [
        ("evaluate", LnGuard.ALL), ("measure_ln", None), ("evaluate", LnGuard.L0_ONLY), ("evaluate", LnGuard.ALL),
    ]  # fmt: skip
    assert report.final_ln_guard is LnGuard.ALL and report.final_alpha_l0 == 1.0
    gauged_source, _ = apply_algebraic_gauges(source)
    assert all(np.array_equal(harness.evaluated[2][k], gauged_source[k]) for k in gauged_source)
    assert harness.breath_input is harness.evaluated[2]
    assert all(c[1] is LnGuard.ALL for c in harness.calls if c[0] in ("suppress_breath", "refine_head"))
    assert [c[2] for c in harness.calls if c[0] == "export"] == [LnGuard.ALL, LnGuard.ALL]
    assert rows[-2:] == [
        ("quantize_and_export_coreml", "export_q8", "MEASURED"),
        ("quantize_and_export_coreml", "export_q4", "FAILED"),
    ]
    assert report.results[-2].details["flags"] == ["--fast-ane", "--gptq"]  # no --guard-l0-only for an ungauged graph
    assert report.results[-2].fitness is None and "no eval-stream binary" in report.results[-2].reason
    assert "3 CPU and 0 GPU ops of 900" in report.results[-1].reason and not report.ok
    if rows[7][2] == "SKIPPED":
        final = load_safetensors_numpy(Path(report.final_checkpoint) / "model.safetensors")
        assert all(np.array_equal(final[k], gauged_source[k]) for k in gauged_source)
    assert all(r.accepted_fitness == report.results[0].fitness.fitness for r in report.results)

    raising, _, _ = _mini_run(
        tmp_path / "b", [fits[0], _fit(nonspeech_tokens=1)], skip_distill=True, corpus_dir=None, export_coreml=True,
        breath_changes=False, head_committed=False, export_raises="q8",
    )  # fmt: skip
    by_step = {r.step: r for r in raising.results}
    assert by_step["suppress_breath_subspace"].decision is Decision.SKIPPED
    assert by_step["export_q8"].decision is Decision.FAILED and "boom" in by_step["export_q8"].reason
    assert by_step["export_q4"].decision is Decision.MEASURED and not raising.ok

    # A bundle that exported cleanly but could not be scored on the device is a failure that keeps its plan report.
    unscored, _, _ = _mini_run(
        tmp_path / "c", [fits[0], _fit(nonspeech_tokens=1)], skip_distill=True, corpus_dir=None, export_coreml=True,
        breath_changes=False, head_committed=False, on_device=True, on_device_raises="q4",
    )  # fmt: skip
    q8_row, q4_row = unscored.results[-2:]
    assert q8_row.decision is Decision.MEASURED and q8_row.fitness.backend is EvalBackend.EVAL_STREAM
    assert q4_row.decision is Decision.FAILED and q4_row.reason.startswith("all ops on the ANE, but the on-device")
    assert q4_row.details["plan_report"]["encoder_t32"]["cpu_ops"] == 0 and not unscored.ok


def test_pipeline_refuses_a_modified_source(tmp_path: Path) -> None:
    weights = _mini_checkpoint(seed=239)
    weights["joint.joint_net.2.bias"][BLANK_ID] = np.float32(pipeline.STOCK_BLANK_BIAS)
    src = tmp_path / "model"
    digest = save_safetensors_numpy(src / "model.safetensors", weights)
    clean = pipeline.inspect_source(src, weights)
    assert clean.dirty_reasons == () and clean.recommended is None and clean.sha256 == digest

    poisoned = {**weights, "joint.joint_net.2.bias": weights["joint.joint_net.2.bias"].copy()}
    poisoned["joint.joint_net.2.bias"][BLANK_ID] += np.float32(1.27)
    centered, _ = apply_algebraic_gauges(weights)
    assert "moved by +1.27" in pipeline.inspect_source(src, poisoned).dirty_reasons[0]
    centered_reasons = pipeline.inspect_source(src, centered).dirty_reasons
    assert (
        len(centered_reasons) == 2 and "already centered" in centered_reasons[1]
    )  # softmax centering moved <blank> too
    assert pipeline.inspect_source(src, poisoned, expected_blank_bias=None).dirty_reasons == ()

    # A patch manifest naming this file as its output, next to the stock copy it was made from.
    (src / "patch_manifest.json").write_text(json.dumps({"output_sha256": digest, "steps": [{"name": "balance_x"}]}))
    shutil.copy(src / "model.safetensors", src / "model.stock.safetensors")
    patched = pipeline.inspect_source(src, weights)
    assert patched.dirty_reasons == ("patch_manifest.json records it as the output of: balance_x",)
    assert patched.recommended == src / "model.stock.safetensors"
    config = PipelineConfig(src=src, out=tmp_path / "out", skip_distill=True)
    harness = _Harness(weights, [_fit()])
    with pytest.raises(DirtySourceError, match=r"patch_manifest\.json.*model\.stock\.safetensors"):
        run_finetune_pipeline(config, harness.ops())
    assert harness.calls == [] and not (tmp_path / "out").exists()  # refused before anything ran or was written
    assert cli.main(["pipeline", "--src", str(src), "--out", str(tmp_path / "out"), "--skip-distill"]) == 2
    # The stock file itself is clean: the manifest describes another file, and resolve_stock_safetensors_path picks it.
    from ane_weights.safetensors_io import read_safetensors_metadata, resolve_stock_safetensors_path

    assert resolve_stock_safetensors_path(src) == src / "model.stock.safetensors"
    assert pipeline.inspect_source(src / "model.stock.safetensors", weights).recommended is None
    (src / "patch_manifest.json").write_text(json.dumps({"output_sha256": "0" * 64, "steps": []}))
    assert pipeline.inspect_source(src, weights).dirty_reasons == ()
    # Chaining `apply_fix_pipeline` onto its own derived output is unconditionally rejected via safetensors metadata.
    derived_dir = tmp_path / "derived_once"
    apply_fix_pipeline(src / "model.stock.safetensors", derived_dir, balance_joint=True)
    assert read_safetensors_metadata(derived_dir / "model.safetensors")["ane_weights_derived"] == "1"
    with pytest.raises(DirtySourceError, match="ane_weights"):
        apply_fix_pipeline(derived_dir, tmp_path / "derived_twice", balance_joint=True)
    with pytest.raises(DirtySourceError, match="ane_weights"):
        run_finetune_pipeline(
            PipelineConfig(src=derived_dir, out=tmp_path / "out2", skip_distill=True),
            harness.ops(),
        )

    for bad in (
        {"out": src}, {"out": tmp_path}, {"skip_distill": False}, {"min_alpha_l0": 0.0}, {"optimizer": "sgd"},
        {"distill_precision": "fp16"}, {"eval_stream_bin": Path("/x")},
        {"out": Path.home() / "Library/Application Support/ane-dictate/x"},
    ):  # fmt: skip
        with pytest.raises(ValueError):
            PipelineConfig(**{"src": src, "out": tmp_path / "o", "skip_distill": True, **bad})


def test_export_helpers_and_plan_check(monkeypatch: pytest.MonkeyPatch) -> None:
    script = Path("export/parakeet_coreml.py")
    monkeypatch.setattr(pipeline.shutil, "which", lambda name: None)
    assert pipeline.export_interpreter(script) == [sys.executable, str(script)]
    monkeypatch.setattr(pipeline.shutil, "which", lambda name: f"/opt/bin/{name}")
    assert pipeline.export_interpreter(script) == ["/opt/bin/uv", "run", "--python", "3.12", "--script", str(script)]
    assert pipeline.export_guard_flags(LnGuard.ALL) == []
    assert pipeline.export_guard_flags(LnGuard.L0_ONLY) == ["--guard-l0-only"]
    assert pipeline.export_guard_flags(LnGuard.NONE) == ["--unguarded-ln"]
    good = {"total_ops": 10, "ane_ops": 10, "cpu_ops": 0, "gpu_ops": 0}
    assert pipeline.check_plan_report({"encoder_t32": good, "encoder_t112": good, "fast_ane": True, "gptq": True}) == []
    bad = pipeline.check_plan_report({"encoder_t32": good, "encoder_t112": {**good, "cpu_ops": 1, "gpu_ops": 2}})
    assert bad == ["encoder_t112: 1 CPU and 2 GPU ops of 10"]
    assert pipeline.check_plan_report({"fast_ane": True}) == ["plan_report.json lists no compiled encoder"]


_FAKE_EVAL_STREAM = """#!/usr/bin/env python3
import json, sys
args = sys.argv[1:]
assert args[args.index("--mode") + 1] == "both" and args[args.index("--backend") + 1] == "parakeet-coreml"
texts = json.load(open(__file__ + ".texts"))
with open(__file__ + ".argv", "w") as log:
    json.dump(args, log)
for wav in [a for a in args if a.endswith(".wav")]:
    kind = wav.rsplit("_", 1)[1][:-4]
    for mode in ("batch", "live"):
        text = texts[mode][kind]
        lags = [900.0 if mode == "live" else None] * len(text.split())
        print(json.dumps({"wav": wav, "mode": mode, "text": text, "word_lags_ms": lags, "audio_s": 1.0}))
"""


def _build_milblob_v2(records: list[tuple[int, bytes, int]]) -> tuple[bytes, list[int]]:
    """Writes a MILBlob v2 file from `(dtype, payload_bytes, padding_bits)` tuples and returns `(blob, offsets)`."""
    buf = bytearray(64)
    struct.pack_into("<II", buf, 0, len(records), 2)
    offsets: list[int] = []
    for dtype, payload, padding_bits in records:
        meta = (len(buf) + 63) & ~63
        if meta > len(buf):
            buf.extend(b"\x00" * (meta - len(buf)))
        data_start = meta + 64
        buf.extend(b"\x00" * 64)
        struct.pack_into("<IIQQQ", buf, meta, 0xDEADBEEF, dtype, len(payload), data_start, padding_bits)
        buf.extend(payload)
        offsets.append(meta)
    return bytes(buf), offsets


def _write_synthetic_coreml_bundle(
    bundle_dir: Path,
    *,
    ln_guard: LnGuard = LnGuard.L0_ONLY,
    shared: bool = True,
    corrupt_fp16_blob: bool = False,
    bad_ln_eps: bool = False,
    hot_dw_without_prescale: bool = False,
    with_dw_prescale: bool = False,
) -> None:
    """Writes a minimal valid 24-layer CoreML `.mlmodelc` + `cpu_head.safetensors` bundle for bundle-audit tests."""
    bundle_dir.mkdir(parents=True, exist_ok=True)
    cpu_head = {
        "encoder.pre_encode.conv.0.weight": np.zeros((SUB_CHANNELS, 3, 3, 1), dtype=np.float32),
        "encoder.pre_encode.conv.0.bias": np.zeros((SUB_CHANNELS,), dtype=np.float32),
        "encoder.pre_encode.conv.2.weight": np.zeros((SUB_CHANNELS, 3, 3, 1), dtype=np.float32),
        "encoder.pre_encode.conv.2.bias": np.zeros((SUB_CHANNELS,), dtype=np.float32),
        "encoder.pre_encode.conv.3.weight": np.zeros((SUB_CHANNELS, 1, 1, SUB_CHANNELS), dtype=np.float32),
        "encoder.pre_encode.conv.3.bias": np.zeros((SUB_CHANNELS,), dtype=np.float32),
        "encoder.pre_encode.conv.5.weight": np.zeros((SUB_CHANNELS, 3, 3, 1), dtype=np.float32),
        "encoder.pre_encode.conv.5.bias": np.zeros((SUB_CHANNELS,), dtype=np.float32),
        "encoder.pre_encode.conv.6.weight": np.zeros((SUB_CHANNELS, 1, 1, SUB_CHANNELS), dtype=np.float32),
        "encoder.pre_encode.conv.6.bias": np.zeros((SUB_CHANNELS,), dtype=np.float32),
        "encoder.pre_encode.out.weight": np.zeros((D_MODEL, SUB_CHANNELS * SUB_FREQ), dtype=np.float32),
        "encoder.pre_encode.out.bias": np.zeros((D_MODEL,), dtype=np.float32),
        "decoder.prediction.embed.weight": np.zeros((VOCAB + 1, PRED_DIM), dtype=np.float32),
        "decoder.prediction.dec_rnn.lstm.0.Wx": np.zeros((4 * PRED_DIM, PRED_DIM), dtype=np.float32),
        "decoder.prediction.dec_rnn.lstm.0.Wh": np.zeros((4 * PRED_DIM, PRED_DIM), dtype=np.float32),
        "decoder.prediction.dec_rnn.lstm.0.bias": np.zeros((4 * PRED_DIM,), dtype=np.float32),
        "decoder.prediction.dec_rnn.lstm.1.Wx": np.zeros((4 * PRED_DIM, PRED_DIM), dtype=np.float32),
        "decoder.prediction.dec_rnn.lstm.1.Wh": np.zeros((4 * PRED_DIM, PRED_DIM), dtype=np.float32),
        "decoder.prediction.dec_rnn.lstm.1.bias": np.zeros((4 * PRED_DIM,), dtype=np.float32),
        "joint.pred.weight": np.zeros((JOINT_DIM, PRED_DIM), dtype=np.float32),
        "joint.pred.bias": np.zeros((JOINT_DIM,), dtype=np.float32),
        "joint.joint_net.2.weight": np.full((OUTPUTS, JOINT_DIM), 0.01, dtype=np.float32),
        "joint.joint_net.2.bias": np.full((OUTPUTS,), 0.25, dtype=np.float32),
    }
    save_safetensors_numpy(bundle_dir / "cpu_head.safetensors", cpu_head)

    dw_w = np.full((D_MODEL, 1, 1, KERNEL), 0.25, dtype=np.float16)
    if hot_dw_without_prescale:
        dw_w[0] = np.float16(20.0)  # L1 = 180 > 128 without l0_dw_sc
    elif with_dw_prescale:
        dw_w[0] = np.float16(10.0)  # L1 = 90 <= 128 emitted, 90 * 8.0 = 720 folded
    dw_sc = np.ones((1, D_MODEL, 1, 1), dtype=np.float16)
    dw_sc[0, 0, 0, 0] = np.float16(8.0)
    f16_ones_1024 = np.ones((D_MODEL,), dtype=np.float16)
    if corrupt_fp16_blob:
        f16_ones_1024[0] = np.float16(np.inf)

    records: list[tuple[int, bytes, int]] = [
        (1, f16_ones_1024.tobytes(), 0),                                          # 0: ones/gamma [1024]
        (1, np.zeros((D_MODEL,), dtype=np.float16).tobytes(), 0),                 # 1: zeros [1024]
        (1, np.zeros((D_MODEL, 3), dtype=np.float16).tobytes(), 0),               # 2: pos_proj [1024, 3]
        (1, dw_w.tobytes(), 0),                                                   # 3: dw_w [1024, 1, 1, 9]
        (1, dw_sc.tobytes(), 0),                                                  # 4: dw_sc [1, 1024, 1, 1]
        (4, np.zeros((4 * D_MODEL, D_MODEL), dtype=np.int8).tobytes(), 0),        # 5: q8 [4096, 1024]
        (1, np.ones((4 * D_MODEL,), dtype=np.float16).tobytes(), 0),              # 6: scale [4096]
        (11, np.zeros((4 * D_MODEL * D_MODEL) // 2, dtype=np.uint8).tobytes(), 0),  # 7: u4 idx [4096, 1024]
        (1, np.zeros((4 * D_MODEL // 32, 16), dtype=np.float16).tobytes(), 0),    # 8: lut [128, 16]
        (1, np.zeros((2 * D_MODEL, D_MODEL), dtype=np.float16).tobytes(), 0),     # 9: fp16 pw1 [2048, 1024]
        (1, np.zeros((JOINT_DIM,), dtype=np.float16).tobytes(), 0),               # 10: enc bias [640]
        (4, np.zeros((3 * D_MODEL, D_MODEL), dtype=np.int8).tobytes(), 0),        # 11: q8 [3072, 1024]
        (1, np.ones((3 * D_MODEL,), dtype=np.float16).tobytes(), 0),              # 12: scale [3072]
        (4, np.zeros((D_MODEL, D_MODEL), dtype=np.int8).tobytes(), 0),            # 13: q8 [1024, 1024]
        (4, np.zeros((JOINT_DIM, D_MODEL), dtype=np.int8).tobytes(), 0),          # 14: q8 [640, 1024]
        (1, np.ones((JOINT_DIM,), dtype=np.float16).tobytes(), 0),                # 15: scale [640]
    ]
    blob_bytes, offs = _build_milblob_v2(records)
    enc_dirs = [bundle_dir / "encoder.mlmodelc"] if shared else [
        bundle_dir / "encoder_t112.mlmodelc",
        bundle_dir / "encoder_t32.mlmodelc",
    ]
    bfile = "@model_path/weights/weight.bin"
    eps_lit = "0x1p-10" if bad_ln_eps else "0x1p-14"
    lines = [
        "program(1.3)",
        "{",
        "    func main<ios18>(tensor<fp16, [1, 1024, 1, 2]> x) {",
    ]
    shape_map = {
        "ff1_up": (4 * D_MODEL, D_MODEL, offs[5], offs[6]),
        "ff1_down": (D_MODEL, 4 * D_MODEL, offs[5], offs[0]),
        "qkv": (3 * D_MODEL, D_MODEL, offs[11], offs[12]),
        "att_out": (D_MODEL, D_MODEL, offs[13], offs[0]),
        "pw1": (2 * D_MODEL, D_MODEL, offs[9], offs[0]),
        "pw2": (D_MODEL, D_MODEL, offs[13], offs[0]),
        "ff2_up": (4 * D_MODEL, D_MODEL, offs[5], offs[6]),
        "ff2_down": (D_MODEL, 4 * D_MODEL, offs[5], offs[0]),
    }
    for i in range(LAYERS):
        for site in ("ff1_ln", "att_ln", "conv_ln", "ff2_ln", "out_ln"):
            ln = f"l{i}_{site}"
            x_in = "x"
            if ln_is_guarded(ln_guard, i):
                lines.append(
                    f'        tensor<fp16, [1, 1024, 1, 2]> {ln}_pdiv = real_div(x = x, y = x)[name = string("{ln}_pdiv")];'  # noqa: E501
                )
                x_in = f"{ln}_pdiv"
            lines.append(
                f'        tensor<fp16, [1024]> {ln}_gamma = const()[name = string("{ln}_gamma"), '
                f'val = tensor<fp16, [1024]>(BLOBFILE(path = string("{bfile}"), offset = uint64({offs[0]})))];'
            )
            lines.append(
                f'        tensor<fp16, [1024]> {ln}_beta = const()[name = string("{ln}_beta"), '
                f'val = tensor<fp16, [1024]>(BLOBFILE(path = string("{bfile}"), offset = uint64({offs[1]})))];'
            )
            lines.append(f'        fp16 {ln}_eps = const()[name = string("{ln}_eps"), val = fp16({eps_lit})];')
            lines.append(
                f'        tensor<fp16, [1, 1024, 1, 2]> {ln} = layer_norm('
                f'beta = {ln}_beta, epsilon = {ln}_eps, gamma = {ln}_gamma, x = {x_in})[name = string("{ln}")];'
            )
        for suffix, (out_c, in_c, d_off, s_off) in shape_map.items():
            op = f"l{i}_{suffix}"
            if suffix == "ff1_up":
                ng = out_c // 32
                lines.append(
                    f'        tensor<fp16, [{out_c}, {in_c}, 1, 1]> {op}_w = constexpr_lut_to_dense('
                    f'indices = tensor<uint4, [{out_c}, {in_c}, 1, 1]>(BLOBFILE(path = string("{bfile}"), '
                    f'offset = uint64({offs[7]}))), lut = tensor<fp16, [{ng}, 1, 1, 1, 16, 1]>('
                    f'BLOBFILE(path = string("{bfile}"), offset = uint64({offs[8]}))))[name = string("{op}_w")];'
                )
            elif suffix == "pw1":
                lines.append(
                    f'        tensor<fp16, [{out_c}, {in_c}, 1, 1]> {op}_w = const()[name = string("{op}_w"), '
                    f'val = tensor<fp16, [{out_c}, {in_c}, 1, 1]>(BLOBFILE(path = string("{bfile}"), '
                    f'offset = uint64({d_off})))];'
                )
            else:
                lines.append(
                    f'        tensor<fp16, [{out_c}, {in_c}, 1, 1]> {op}_w = constexpr_blockwise_shift_scale('
                    f'data = tensor<int8, [{out_c}, {in_c}, 1, 1]>(BLOBFILE(path = string("{bfile}"), '
                    f'offset = uint64({d_off}))), scale = tensor<fp16, [{out_c}, 1, 1, 1]>('
                    f'BLOBFILE(path = string("{bfile}"), offset = uint64({s_off}))))[name = string("{op}_w")];'
                )
            lines.append(
                f'        tensor<fp16, [1, {out_c}, 1, 2]> {op} = conv(weight = {op}_w, x = x)[name = string("{op}")];'
            )
        lines.append(
            f'        tensor<fp16, [1024, 1, 1, 9]> l{i}_dw_w = const()[name = string("l{i}_dw_w"), '
            f'val = tensor<fp16, [1024, 1, 1, 9]>(BLOBFILE(path = string("{bfile}"), offset = uint64({offs[3]})))];'
        )
        lines.append(
            f'        tensor<fp16, [1024]> l{i}_dw_b = const()[name = string("l{i}_dw_b"), '
            f'val = tensor<fp16, [1024]>(BLOBFILE(path = string("{bfile}"), offset = uint64({offs[1]})))];'
        )
        lines.append(
            f'        tensor<fp16, [1, 1024, 1, 2]> l{i}_dw = '
            f'conv(bias = l{i}_dw_b, weight = l{i}_dw_w, x = x)[name = string("l{i}_dw")];'
        )
        if with_dw_prescale and i == 0:
            lines.append(
                f'        tensor<fp16, [1, 1024, 1, 1]> l{i}_dw_sc_y = const()[name = string("l{i}_dw_sc_y"), '
                f'val = tensor<fp16, [1, 1024, 1, 1]>(BLOBFILE(path = string("{bfile}"), offset = uint64({offs[4]})))];'
            )
            lines.append(
                f'        tensor<fp16, [1, 1024, 1, 2]> l{i}_dw_sc = '
                f'mul(x = l{i}_dw, y = l{i}_dw_sc_y)[name = string("l{i}_dw_sc")];'
            )
        lines.append(f'        tensor<fp16, [1, 8, 128, 2]> l{i}_q = reshape(x = x)[name = string("l{i}_q")];')
        lines.append(
            f'        tensor<fp16, [1, 8, 128, 1]> l{i}_bu = const()[name = string("l{i}_bu"), '
            f'val = tensor<fp16, [1, 8, 128, 1]>(BLOBFILE(path = string("{bfile}"), offset = uint64({offs[1]})))];'
        )
        lines.append(
            f'        tensor<fp16, [1, 8, 128, 2]> l{i}_qu = add(x = l{i}_q, y = l{i}_bu)[name = string("l{i}_qu")];'
        )
        lines.append(
            f'        tensor<fp16, [1, 8, 128, 2]> l{i}_qv = add(x = l{i}_q, y = l{i}_bu)[name = string("l{i}_qv")];'
        )
        lines.append(
            f'        tensor<fp16, [1, 8, 128, 3]> l{i}_pos = const()[name = string("l{i}_pos"), '
            f'val = tensor<fp16, [1, 8, 128, 3]>(BLOBFILE(path = string("{bfile}"), offset = uint64({offs[2]})))];'
        )
        lines.append(
            f'        tensor<fp16, [1, 8, 2, 3]> l{i}_bd_mm = '
            f'matmul(x = l{i}_qv, y = l{i}_pos)[name = string("l{i}_bd_mm")];'
        )
    lines.append(
        f'        tensor<fp16, [{JOINT_DIM}, {D_MODEL}, 1, 1]> enc_w = constexpr_blockwise_shift_scale('
        f'data = tensor<int8, [{JOINT_DIM}, {D_MODEL}, 1, 1]>(BLOBFILE(path = string("{bfile}"), '
        f'offset = uint64({offs[14]}))), scale = tensor<fp16, [{JOINT_DIM}, 1, 1, 1]>('
        f'BLOBFILE(path = string("{bfile}"), offset = uint64({offs[15]}))))[name = string("enc_w")];'
    )
    lines.append(
        f'        tensor<fp16, [{JOINT_DIM}]> enc_b = const()[name = string("enc_b"), '
        f'val = tensor<fp16, [{JOINT_DIM}]>(BLOBFILE(path = string("{bfile}"), offset = uint64({offs[10]})))];'
    )
    lines.append(
        f'        tensor<fp16, [1, {JOINT_DIM}, 1, 2]> enc = conv(bias = enc_b, weight = enc_w, x = x)[name = string("enc")];'  # noqa: E501
    )
    lines.append("    } -> (enc);")
    lines.append("}")
    mil_text = "\n".join(lines) + "\n"
    for enc_dir in enc_dirs:
        (enc_dir / "weights").mkdir(parents=True, exist_ok=True)
        (enc_dir / "weights" / "weight.bin").write_bytes(blob_bytes)
        (enc_dir / "model.mil").write_text(mil_text, encoding="utf-8")


def test_audit_exported_coreml_bundle_checks_guards_prescale_and_finiteness(tmp_path: Path) -> None:
    short_bundle = EvalBundle(
        clips=(
            _clip(EvalSubset.HUMAN, "one", seconds=0.05),
            _clip(EvalSubset.QUIET, "two", seconds=0.05),
            _clip(EvalSubset.NONSPEECH, "", seconds=0.05),
        ),
        stress=(np.zeros(800, dtype=np.float32),),
        audit_speech=(),
    )
    b_l0 = tmp_path / "b_l0"
    _write_synthetic_coreml_bundle(b_l0, ln_guard=LnGuard.L0_ONLY, with_dw_prescale=True)
    res = pipeline.audit_exported_coreml_bundle(b_l0, eval_bundle=short_bundle)
    assert res["ln_guard"] is LnGuard.L0_ONLY
    assert res["dw_prescale_layers"] == [0]
    assert res["max_folded_dw_l1"] == pytest.approx(720.0, rel=1e-3)
    # Verify reconstructed depthwise folded weight matches ground truth: 10.0 * 8.0 = 80.0 per tap.
    cpu_head = {"joint.joint_net.2.bias": np.zeros((OUTPUTS,), dtype=np.float32)}
    _, rec_weights = pipeline._audit_single_mlmodelc(b_l0 / "encoder.mlmodelc", cpu_head)
    assert float(np.max(np.abs(rec_weights["encoder.layers.0.conv.depthwise_conv.weight"][0]))) == pytest.approx(
        80.0, rel=1e-3
    )
    assert res["compression_op_counts"] == {
        "constexpr_lut_to_dense": LAYERS,
        "const": LAYERS,
        "constexpr_blockwise_shift_scale": LAYERS * 6 + 1,
    }
    assert res["sticky_inf_count"] == 0

    b_all = tmp_path / "b_all"
    _write_synthetic_coreml_bundle(b_all, ln_guard=LnGuard.ALL, shared=False)
    assert pipeline.audit_exported_coreml_bundle(b_all, eval_bundle=short_bundle)["ln_guard"] is LnGuard.ALL

    # Verify audit_exported_coreml_bundle also accepts F16-encoded cpu_head.safetensors and rejects non-finite F16.
    from safetensors import safe_open

    with safe_open(str(b_all / "cpu_head.safetensors"), framework="numpy") as f:
        head_f16 = {k: np.asarray(f.get_tensor(k), dtype=np.float16) for k in f.keys()}
    save_safetensors_numpy(b_all / "cpu_head.safetensors", head_f16)
    assert pipeline.audit_exported_coreml_bundle(b_all, eval_bundle=short_bundle)["ln_guard"] is LnGuard.ALL

    # Separate buckets pass reconstruct_weights=False for extra buckets.
    calls: list[bool] = []
    orig_audit = pipeline._audit_single_mlmodelc

    def _spy_audit(enc_dir: Path, head: dict[str, np.ndarray], *, reconstruct_weights: bool = True):
        calls.append(reconstruct_weights)
        return orig_audit(enc_dir, head, reconstruct_weights=reconstruct_weights)

    orig_fn = pipeline._audit_single_mlmodelc
    pipeline._audit_single_mlmodelc = _spy_audit  # type: ignore[assignment]
    try:
        pipeline.audit_exported_coreml_bundle(b_all, eval_bundle=short_bundle)
    finally:
        pipeline._audit_single_mlmodelc = orig_fn  # type: ignore[assignment]
    assert calls == [True, False]

    b_none = tmp_path / "b_none"
    _write_synthetic_coreml_bundle(b_none, ln_guard=LnGuard.NONE)
    assert pipeline.audit_exported_coreml_bundle(b_none, eval_bundle=short_bundle)["ln_guard"] is LnGuard.NONE

    b_inf = tmp_path / "b_inf"
    _write_synthetic_coreml_bundle(b_inf, corrupt_fp16_blob=True)
    with pytest.raises(ValueError, match="non-finite FP16 weight record"):
        pipeline.audit_exported_coreml_bundle(b_inf)

    b_eps = tmp_path / "b_eps"
    _write_synthetic_coreml_bundle(b_eps, bad_ln_eps=True)
    with pytest.raises(ValueError, match="epsilon="):
        pipeline.audit_exported_coreml_bundle(b_eps)

    b_dw = tmp_path / "b_dw"
    _write_synthetic_coreml_bundle(b_dw, hot_dw_without_prescale=True)
    with pytest.raises(ValueError, match="emitted L1"):
        pipeline.audit_exported_coreml_bundle(b_dw)


def test_milblob_v2_unaligned_eof_and_int4_decoding(tmp_path: Path) -> None:
    # Final record payload of 6 bytes (not 64-byte aligned): valid unpadded and zero-padded, rejected if dirty.
    fp16_tail = np.array([1.5, -2.25, 3.0], dtype=np.float16)
    int4_vals = np.array([-8, -1, 0, 5, 7], dtype=np.int8)
    packed_bytes = bytearray()
    nibbles = [int(v) & 0x0F for v in int4_vals]
    for i in range(0, len(nibbles), 2):
        lo = nibbles[i]
        hi = nibbles[i + 1] if i + 1 < len(nibbles) else 0
        packed_bytes.append(lo | (hi << 4))
    records = [
        (8, bytes(packed_bytes), 4),
        (1, fp16_tail.tobytes(), 0),
    ]
    raw_blob, offs = _build_milblob_v2(records)
    assert len(raw_blob) % 64 != 0

    unaligned = tmp_path / "unaligned.bin"
    unaligned.write_bytes(raw_blob)
    with unaligned.open("rb") as f, mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ) as mm:
        idx = pipeline._index_milblob_v2(mm, unaligned)
        decoded_i4 = pipeline._decode_milblob_tensor(mm, idx, offs[0], (5,))
        decoded_f16 = pipeline._decode_milblob_tensor(mm, idx, offs[1], (3,))
    assert decoded_i4.dtype == np.int8 and np.array_equal(decoded_i4, int4_vals)
    assert np.allclose(decoded_f16, fp16_tail.astype(np.float32))

    # 64-byte zero-padded EOF is also accepted; non-zero trailing padding is rejected.
    pad_len = ((len(raw_blob) + 63) & ~63) - len(raw_blob)
    padded = tmp_path / "padded.bin"
    padded.write_bytes(raw_blob + b"\x00" * pad_len)
    with padded.open("rb") as f, mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ) as mm:
        assert len(pipeline._index_milblob_v2(mm, padded)) == 2

    dirty = tmp_path / "dirty.bin"
    dirty.write_bytes(raw_blob + b"\x00" * (pad_len - 1) + b"\x01")
    with dirty.open("rb") as f, mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ) as mm:
        with pytest.raises(ValueError, match="non-zero trailing padding"):
            pipeline._index_milblob_v2(mm, dirty)


def test_audit_reconstructs_linear_pos_without_pinv_blowup(tmp_path: Path) -> None:
    t_pos = 112
    rng = np.random.default_rng(7)
    true_pos_w = (0.02 * rng.standard_normal((D_MODEL, D_MODEL))).astype(np.float32)
    pos_planar = np.array(relative_positions_mlx(t_pos)[0], dtype=np.float32).T
    pos_proj_f16 = (true_pos_w @ pos_planar).astype(np.float16)

    bundle_dir = tmp_path / "pos_bundle"
    _write_synthetic_coreml_bundle(bundle_dir, ln_guard=LnGuard.L0_ONLY)
    enc_dir = bundle_dir / "encoder.mlmodelc"
    # Replace the pos blob and MIL shape with t_pos=112 (223 columns).
    mil_text = (enc_dir / "model.mil").read_text(encoding="utf-8")
    mil_text = mil_text.replace("tensor<fp16, [1, 8, 128, 3]>", f"tensor<fp16, [1, 8, 128, {2 * t_pos - 1}]>")
    mil_text = mil_text.replace("tensor<fp16, [1, 8, 2, 3]>", f"tensor<fp16, [1, 8, 2, {2 * t_pos - 1}]>")
    (enc_dir / "model.mil").write_text(mil_text, encoding="utf-8")

    # Rebuild weight.bin replacing record 2 (pos_proj) with pos_proj_f16 and patching its offset/size in model.mil.
    f16_ones_1024 = np.ones((D_MODEL,), dtype=np.float16)
    records: list[tuple[int, bytes, int]] = [
        (1, f16_ones_1024.tobytes(), 0),
        (1, np.zeros((D_MODEL,), dtype=np.float16).tobytes(), 0),
        (1, pos_proj_f16.tobytes(), 0),
        (1, np.full((D_MODEL, 1, 1, KERNEL), 0.25, dtype=np.float16).tobytes(), 0),
        (1, np.ones((1, D_MODEL, 1, 1), dtype=np.float16).tobytes(), 0),
        (4, np.zeros((4 * D_MODEL, D_MODEL), dtype=np.int8).tobytes(), 0),
        (1, np.ones((4 * D_MODEL,), dtype=np.float16).tobytes(), 0),
        (11, np.zeros((4 * D_MODEL * D_MODEL) // 2, dtype=np.uint8).tobytes(), 0),
        (1, np.zeros((4 * D_MODEL // 32, 16), dtype=np.float16).tobytes(), 0),
        (1, np.zeros((2 * D_MODEL, D_MODEL), dtype=np.float16).tobytes(), 0),
        (1, np.zeros((JOINT_DIM,), dtype=np.float16).tobytes(), 0),
        (4, np.zeros((3 * D_MODEL, D_MODEL), dtype=np.int8).tobytes(), 0),
        (1, np.ones((3 * D_MODEL,), dtype=np.float16).tobytes(), 0),
        (4, np.zeros((D_MODEL, D_MODEL), dtype=np.int8).tobytes(), 0),
        (4, np.zeros((JOINT_DIM, D_MODEL), dtype=np.int8).tobytes(), 0),
        (1, np.ones((JOINT_DIM,), dtype=np.float16).tobytes(), 0),
    ]
    _, old_offs = _build_milblob_v2(
        [(1, np.zeros((D_MODEL, 3), dtype=np.float16).tobytes(), 0) if i == 2 else r for i, r in enumerate(records)]
    )
    new_blob, new_offs = _build_milblob_v2(records)
    for old_o, new_o in zip(reversed(old_offs), reversed(new_offs), strict=True):
        if old_o != new_o:
            mil_text = mil_text.replace(f"uint64({old_o})", f"uint64({new_o})")
    (enc_dir / "model.mil").write_text(mil_text, encoding="utf-8")
    (enc_dir / "weights" / "weight.bin").write_bytes(new_blob)

    cpu_head = {"joint.joint_net.2.bias": np.zeros((OUTPUTS,), dtype=np.float32)}
    _, weights = pipeline._audit_single_mlmodelc(enc_dir, cpu_head)
    rec_pos_w = weights["encoder.layers.0.self_attn.linear_pos.weight"]
    assert float(np.max(np.abs(rec_pos_w))) < 2.0
    rec_proj = rec_pos_w @ pos_planar
    assert np.allclose(rec_proj, pos_proj_f16.astype(np.float32), atol=5e-3)


def test_stock_baseline_checks_plan_report(tmp_path: Path) -> None:
    fits = [_fit(nonspeech_tokens=2)]
    bad_report, _, _ = _mini_run(
        tmp_path,
        fits,
        skip_distill=True,
        export_coreml=True,
        on_device=True,
        cpu_ops={"q8": 3},
        eval_stream_bin=tmp_path / "eval-stream",
    )
    assert _rows(bad_report)[1] == ("stock_baseline", "export_q8", "FAILED")
    assert "not fully on the ANE" in bad_report.results[1].reason


def test_evaluate_exported_fitness_reads_batch_and_live_runs(tmp_path: Path) -> None:
    clips = (
        _clip(EvalSubset.HUMAN, "one two three four"),
        _clip(EvalSubset.TTS, "five six, seven eight."),
        _clip(EvalSubset.QUIET, "nine ten"),
        _clip(EvalSubset.NONSPEECH, ""),
    )
    bundle = EvalBundle(clips=clips, stress=(np.zeros(1600, dtype=np.float32),), audit_speech=())
    binary = tmp_path / "eval-stream"
    binary.write_text(_FAKE_EVAL_STREAM)
    binary.chmod(0o755)
    texts = {
        "batch": {"human": "one two three four", "tts": "five six, seven eight.", "quiet": "nine ten", "nonspeech": ""},
        "live": {"human": "one two three", "tts": "five six seven eight", "quiet": "nine", "nonspeech": "uh yeah"},
    }
    Path(f"{binary}.texts").write_text(json.dumps(texts))
    _write_synthetic_coreml_bundle(tmp_path / "model" / "coreml_q4", ln_guard=LnGuard.L0_ONLY)
    fit = pipeline.evaluate_exported_fitness(binary, tmp_path / "model", "q4", bundle, tmp_path / "wavs")
    assert fit.backend is EvalBackend.EVAL_STREAM and fit.ln_guard is LnGuard.L0_ONLY
    assert fit.batch_norm_wer_pct == 0.0 and fit.live_norm_wer_pct == pytest.approx(100.0 / 8)
    assert fit.quiet_norm_wer_pct == 50.0 and fit.punct_f1 == 100.0  # punctuation from the batch pass
    assert fit.nonspeech_tokens == 2 and fit.filler_words == 1  # words of the live pass; "uh" is the hesitation
    assert fit.mean_lag_s == pytest.approx(0.9)
    # Weight health comes from auditing the exported bundle directly.
    assert fit.max_folded_dw_l1 == pytest.approx(2.25)
    assert fit.sticky_inf_count == 0
    # The live pass dropped "four" and "ten": 2 deletions over 10 reference words. Every word lags 900 ms.
    assert fit.deletion_rate_pct == pytest.approx(20.0) and fit.p90_lag_s == pytest.approx(0.9)
    assert (fit.speech_ref_words, fit.quiet_ref_words) == (8, 2)
    assert fit.ece is None and fit.padding_waste_pct is None and fit.multilingual_norm_wer_pct is None
    expected = 1.0 * 12.5 + 0.5 * 0.0 + 1.5 * 50.0 + 5.0 * 2 + 2.0 * 1 + 0.35 * 20.0
    expected += 0.75 * (0.9 - 0.24) + 2.0 * (0.9 - 0.65) + 1.5 * (0.9 - 0.85)
    assert fit.composite_loss == pytest.approx(expected)

    # With word confidences and bucket telemetry in the rows, calibration is scored and padding recorded.
    telemetry = tmp_path / "eval-stream-telemetry"
    row = '{"wav": wav, "mode": mode, "text": text, "word_lags_ms": lags, "audio_s": 1.0'
    assert row in _FAKE_EVAL_STREAM
    extra = ', "word_confs": [0.9] * len(text.split()), "valid_frames": 24, "bucket_frames": 32'
    telemetry.write_text(_FAKE_EVAL_STREAM.replace(row, row + extra))
    telemetry.chmod(0o755)
    Path(f"{telemetry}.texts").write_text(json.dumps(texts))
    measured = pipeline.evaluate_exported_fitness(telemetry, tmp_path / "model", "q4", bundle, tmp_path / "wavs2")
    # Live words: 8 correct on speech, "uh yeah" wrong on the non-speech clip, all at confidence 0.9.
    assert measured.ece == pytest.approx(abs(8 - 0.9 * 10) / 10)
    assert measured.padding_waste_pct == 25.0
    assert measured.composite_loss == pytest.approx(expected + 2.0 * (0.1 - 0.05))
    partial = tmp_path / "eval-stream-partial"
    partial.write_text(_FAKE_EVAL_STREAM.replace(row, row + ', **({"word_confs": [0.9]} if kind == "quiet" else {})'))
    partial.chmod(0o755)
    Path(f"{partial}.texts").write_text(json.dumps(texts))
    with pytest.raises(RuntimeError, match="live rows carry word_confs"):
        pipeline.evaluate_exported_fitness(partial, tmp_path / "model", "q4", bundle, tmp_path / "wavs3")
    argv = json.loads(Path(f"{binary}.argv").read_text())
    assert argv[:8] == [
        "--backend", "parakeet-coreml", "--precision", "q4", "--model", str(tmp_path / "model"), "--mode", "both",
    ]  # fmt: skip
    assert [Path(a).name for a in argv[8:]] == ["000_human.wav", "001_tts.wav", "002_quiet.wav", "003_nonspeech.wav"]

    failing = tmp_path / "failing"
    failing.write_text("#!/bin/sh\necho no bundle >&2\nexit 4\n")
    failing.chmod(0o755)
    with pytest.raises(RuntimeError, match=r"failed \(4\): no bundle"):
        pipeline.evaluate_exported_fitness(failing, tmp_path / "model", "q8", bundle, tmp_path / "wavs")


def test_pipeline_cli_shares_one_argument_definition(monkeypatch: pytest.MonkeyPatch) -> None:
    assert Command.PIPELINE.value == "pipeline" and Command("pipeline") is Command.PIPELINE
    argv = ["--src", "/s/model", "--out", "/o", "--corpus-dir", "/c", "--distill-precision", "q8", "--epochs", "2",
            "--lr", "1e-5", "--optimizer", "adamw", "--export-coreml", "--eval-stream-bin", "/b/eval-stream",
            "--json", "/r.json"]  # fmt: skip
    standalone = argparse.ArgumentParser()
    pipeline.add_pipeline_arguments(standalone)
    expected = vars(standalone.parse_args(argv))
    via_cli = vars(cli.build_parser().parse_args(["pipeline", *argv]))
    assert via_cli.pop("command") == "pipeline" and via_cli == expected
    assert "pipeline" in cli.build_parser().format_help()

    config = pipeline.config_from_args(standalone.parse_args(argv))
    assert (config.distill_precision, config.epochs, config.lr, config.optimizer) == ("q8", 2, 1e-5, "adamw")
    assert config.export_coreml and config.eval_stream_bin == Path("/b/eval-stream") and not config.skip_distill
    defaults = pipeline.config_from_args(standalone.parse_args(["--src", "/s/model", "--out", "/o", "--skip-distill"]))
    assert (defaults.optimizer, defaults.distill_precision, defaults.min_alpha_l0, defaults.max_abs_blank) == (
        "muon", "q4", 0.05, 0.15,
    )  # fmt: skip
    assert (
        defaults.max_human,
        defaults.max_tts,
        defaults.max_quiet,
        defaults.max_nonspeech,
        defaults.audit_speech_clips,
        defaults.max_multilingual_per_lang,
        defaults.cma_clips,
        defaults.cma_max_evals,
    ) == (12, 24, 8, 16, 2, 4, 24, 600)
    assert defaults.corpus_dir is None and not defaults.export_coreml
    json.dumps(defaults.to_dict(), allow_nan=False)

    with pytest.raises(ValueError, match="Non-finite float"):
        pipeline.json_safe({"metric": math.nan})
    with pytest.raises(ValueError, match="Non-finite float"):
        pipeline.json_safe([1.0, math.inf])
    with pytest.raises(ValueError, match="max_human"):
        PipelineConfig(src=Path("/s/model"), out=Path("/o"), skip_distill=True, max_human=-1)

    seen: list[argparse.Namespace] = []
    monkeypatch.setattr(pipeline, "run_pipeline_args", lambda args: seen.append(args) or 5)
    assert cli.main(["pipeline", *argv]) == 5
    assert [{k: v for k, v in vars(a).items() if k != "command"} for a in seen] == [expected]
    with pytest.raises(SystemExit):
        cli.build_parser().parse_args(["pipeline"])
    exported = pipeline.__all__
    assert sorted(set(exported)) == sorted(exported) and all(hasattr(pipeline, name) for name in exported)


def test_build_eval_bundle_fails_loudly_on_missing_multilingual_manifests(tmp_path: Path) -> None:
    from ane_weights.audio import write_wav_f32

    tiny_cache = tmp_path / "tiny_cache"
    for sub_name, payload, wav_name in (
        ("librispeech_human", [{"id": "h0", "wav": "h0.wav", "ref": "hello world"}], "h0.wav"),
        ("neural_tts_test", {"clips": [{"id": "t0", "wav": "t0.wav", "text": "test sentence"}]}, "t0.wav"),
    ):
        d = tiny_cache / sub_name
        d.mkdir(parents=True)
        (d / "manifest.json").write_text(json.dumps(payload), encoding="utf-8")
        write_wav_f32(d / wav_name, np.full(1600, 0.1, dtype=np.float32))
    with pytest.raises(FileNotFoundError, match="multilingual evaluation bundle needs"):
        pipeline.build_eval_bundle(tiny_cache, max_human=1, max_tts=1, max_quiet=1, max_multilingual_per_lang=2)


# --- the real evaluator ---------------------------------------------------------------------------------------

_CACHE = default_cache_dir()
_REAL_EVAL = (
    STOCK_CHECKPOINT.is_file()
    and (_CACHE / "librispeech_human/manifest.json").is_file()
    and (_CACHE / "neural_tts_test/manifest.json").is_file()
    and shutil.which("say") is not None
)


@pytest.mark.skipif(not _REAL_EVAL, reason="Stock Parakeet checkpoint, cached corpora or macOS say not present")
def test_real_stock_checkpoint_fitness_and_bundle_determinism() -> None:
    bundle = pipeline.build_eval_bundle(max_human=3, max_tts=4, max_quiet=2, max_nonspeech=4, audit_speech_clips=0)
    again = pipeline.build_eval_bundle(max_human=3, max_tts=4, max_quiet=2, max_nonspeech=4, audit_speech_clips=0)
    assert [c.clip_id for c in bundle.clips] == [c.clip_id for c in again.clips]
    assert all(np.array_equal(a.audio, b.audio) for a, b in zip(bundle.clips, again.clips, strict=True))
    subsets = [c.subset for c in bundle.clips]
    assert (subsets.count(EvalSubset.HUMAN), subsets.count(EvalSubset.TTS), subsets.count(EvalSubset.QUIET)) == (
        3,
        4,
        2,
    )
    assert subsets.count(EvalSubset.NONSPEECH) > 4  # the cached clips plus the trigger bank
    quiet = [c for c in bundle.clips if c.subset is EvalSubset.QUIET]
    assert all(
        float(np.sqrt(np.mean(c.audio.astype(np.float64) ** 2))) == pytest.approx(0.0025, rel=0.01) for c in quiet
    )
    assert len(bundle.stress) == 3 and max(float(np.max(np.abs(s))) for s in bundle.stress) == 1.0  # 0 dBFS

    fit = pipeline.evaluate_checkpoint_fitness(STOCK_CHECKPOINT, bundle, ln_guard=LnGuard.ALL)
    assert fit.backend is EvalBackend.MLX and fit.ln_guard is LnGuard.ALL and fit.mean_lag_s is None
    assert fit.sticky_inf_count == 0  # the shipped graph, guarded everywhere, never latches
    assert fit.live_norm_wer_pct == fit.batch_norm_wer_pct < 10.0  # one MLX decode stands for both modes
    assert fit.blank_bias == pytest.approx(pipeline.STOCK_BLANK_BIAS)
    assert 0.0 < fit.fitness <= 100.0 and fit.fitness == pytest.approx(100.0 / (1.0 + fit.composite_loss))
    assert fit.max_ln_sum_x2 < 32768.0 and fit.max_folded_dw_l1 > 0.0
    assert (fit.speech_clips, fit.quiet_clips) == (7, 2)
    # Without the peak guard the same weights overflow the accumulator, and the fitness says so.
    unguarded = pipeline.ane_accumulator_health(load_safetensors_numpy(STOCK_CHECKPOINT), bundle, LnGuard.L0_ONLY)
    assert unguarded["sticky_inf_count"] > 0 and unguarded["max_ln_sum_x2"] > 32768.0
    assert dataclasses.replace(fit, **unguarded).fitness < 0.1


def test_pipeline_skips_l0_guard_when_variance_limited_layers_recommend_all(tmp_path: Path) -> None:
    """When variance_limited_layers yields recommended_ln_guard == 'all', Stage 1/3 skip L0_ONLY evaluation."""
    weights = _mini_checkpoint(seed=241)
    src = tmp_path / "src"
    save_safetensors_numpy(src / "model.safetensors", weights)
    (src / "tokenizer.vocab").write_text("x\n")

    fits = [
        _fit(nonspeech_tokens=1),  # 0 baseline (ALL)
        _fit(nonspeech_tokens=1),  # 1 algebraic_gauges_only (ALL) - L0_ONLY is skipped!
        _fit(nonspeech_tokens=1, live_norm_wer_pct=2.2),  # 2 distill_as_trained
        _fit(nonspeech_tokens=1, live_norm_wer_pct=1.8),  # 3 all_layer_guard (ALL) - L0_ONLY skipped!
    ]
    harness = _Harness(weights, fits, breath_changes=False, head_committed=False)
    # Layer 1 has huge sum(x^2) and tiny min_var=1.0 -> variance_limited_layers == [1], recommended_ln_guard == 'all'.
    target = LN_UNGUARDED_TARGET_SUM_X2
    harness.measure = _consistent_ln_stats(
        weights, (1e9, 1e4 * target, 3e3), min_var=(0.0, 1.0, 50.0)
    )
    config = PipelineConfig(
        src=src, out=tmp_path / "out", corpus_dir=tmp_path / "corpus", expected_blank_bias=None
    )
    report = run_finetune_pipeline(config, harness.ops())
    assert _rows(report)[:5] == [
        ("stock_baseline", "measure", "BASELINE"),
        ("algebraic_pre_canonicalize", "gauges_and_residual_scale", "SKIPPED"),
        ("algebraic_pre_canonicalize", "algebraic_gauges_only", "KEPT"),
        ("ane_ste_distill", "distill_as_trained", "MEASURED"),
        ("post_distill_recanonicalize", "gauges_and_residual_scale", "SKIPPED"),
    ]
    assert report.results[5].step == "all_layer_guard" and report.results[5].decision is Decision.KEPT
    assert "variance_limited_layers" in report.results[1].reason
    assert "variance_limited_layers" in report.results[4].reason
    assert report.final_ln_guard is LnGuard.ALL
    # Stage 1 kept LnGuard.ALL, so Stage 2 distill and eval also receive LnGuard.ALL (no L0_ONLY evaluation).
    eval_guards = [c[1] for c in harness.calls if c[0] == "evaluate"]
    assert eval_guards == [LnGuard.ALL, LnGuard.ALL, LnGuard.ALL, LnGuard.ALL]
    assert [c[2] for c in harness.calls if c[0] == "distill"] == [LnGuard.ALL]


def test_default_model_dir_and_companion_files_policy() -> None:
    assert "vocab.txt" not in COMPANION_FILES
    assert COMPANION_FILES == ("config.json", "tokenizer.vocab", "tokenizer.model")
    assert default_model_dir() == Path.home() / "Library/Application Support/ane-dictate/parakeet"
    assert default_model_dir("model") == Path.home() / "Library/Application Support/ane-dictate/model"
    with pytest.raises(ValueError):
        default_model_dir("../bad")


def test_ane_accumulator_health_counts_joint_enc_sticky_inf(monkeypatch: pytest.MonkeyPatch) -> None:
    """ane_accumulator_health must include joint_enc sticky-Inf events, not only encoder layers 0..23."""
    bundle = EvalBundle(
        clips=(
            EvalClip("h0", EvalSubset.HUMAN, np.zeros(1600, dtype=np.float32), "hello"),
            EvalClip("q0", EvalSubset.QUIET, np.zeros(1600, dtype=np.float32), "hello"),
        ),
        stress=(np.zeros(1600, dtype=np.float32),),
        audit_speech=(),
    )
    fake_audit = {
        "emitted_ln_sticky_inf_instances": 0,
        "per_layer_max": [
            {
                "ln_guarded": True,
                "peak_norm_025_ln_max_sum_x2": 100.0,
                "raw_ln_max_sum_x2": 100.0,
                "conv1x1_q8_after_fix_sticky_inf": 0,
                "dw_conv_after_fix_sticky_inf": 0,
                "matmul_sticky_inf": 0,
            }
        ],
        "clips": [{"joint_enc": {"q8_prescale": {"sticky_inf_count": 3}, "fp16": {"sticky_inf_count": 0}}}],
    }
    monkeypatch.setattr(pipeline, "audit_ane_weights", lambda *_a, **_kw: fake_audit)
    health = pipeline.ane_accumulator_health({}, bundle, LnGuard.ALL)
    assert health["sticky_inf_count"] == 3


def test_pipeline_falls_back_to_all_layer_guard_on_floating_point_error(tmp_path: Path) -> None:
    """FloatingPointError in an unguarded L0_ONLY evaluation must trigger the LnGuard.ALL fallback in Stages 1 and 3."""
    # Stage 1: L0_ONLY raises FloatingPointError (None in fits) -> falls back to algebraic_gauges_only (LnGuard.ALL).
    fits_s1 = [
        _fit(nonspeech_tokens=1),  # 0 baseline (ALL)
        None,  # 1 gauges_and_residual_scale (L0_ONLY) raises FloatingPointError
        _fit(nonspeech_tokens=1),  # 1 algebraic_gauges_only (ALL) fallback -> KEPT
    ]
    rep_s1, harness_s1, _ = _mini_run(
        tmp_path / "s1", fits_s1, skip_distill=True, corpus_dir=None, breath_changes=False, head_committed=False
    )
    assert _rows(rep_s1)[:3] == [
        ("stock_baseline", "measure", "BASELINE"),
        ("algebraic_pre_canonicalize", "gauges_and_residual_scale", "ROLLED_BACK"),
        ("algebraic_pre_canonicalize", "algebraic_gauges_only", "KEPT"),
    ]
    assert rep_s1.final_ln_guard is LnGuard.ALL
    assert [c[1] for c in harness_s1.calls if c[0] == "evaluate"] == [LnGuard.ALL, LnGuard.L0_ONLY, LnGuard.ALL]

    # Stage 3: L0_ONLY raises FloatingPointError -> falls back to all_layer_guard (LnGuard.ALL).
    fits_s3 = [
        _fit(),  # 0 baseline (ALL)
        _fit(),  # 1 gauges_and_residual_scale (L0_ONLY) -> KEPT
        _fit(live_norm_wer_pct=2.0),  # 2 distill_as_trained
        None,  # 3 gauges_and_residual_scale (L0_ONLY) raises FloatingPointError
        _fit(live_norm_wer_pct=1.8),  # 3 all_layer_guard (ALL) fallback -> KEPT
    ]
    rep_s3, harness_s3, _ = _mini_run(tmp_path / "s3", fits_s3, breath_changes=False, head_committed=False)
    assert _rows(rep_s3)[3:5] == [
        ("post_distill_recanonicalize", "gauges_and_residual_scale", "ROLLED_BACK"),
        ("post_distill_recanonicalize", "all_layer_guard", "KEPT"),
    ]
    assert rep_s3.final_ln_guard is LnGuard.ALL


def test_gate_rejects_nan_or_negative_tolerances() -> None:
    with pytest.raises(ValueError, match="tolerance"):
        pipeline.Gate(tolerance=float("nan"))
    with pytest.raises(ValueError, match="tolerance"):
        pipeline.Gate(tolerance=-0.01)
    with pytest.raises(ValueError, match="max_loss_increase"):
        pipeline.Gate(max_loss_increase=float("nan"))
    with pytest.raises(ValueError, match="max_loss_increase"):
        pipeline.Gate(max_loss_increase=-1.0)


def test_calibration_set_preserves_clip_languages_without_english_itn(tmp_path: Path) -> None:
    """CalibrationSet / load_manifest_clips / score_head_variants must score non-English clips in their own language."""
    from ane_weights.calibration import (
        CalibrationSet,
        TdtHead,
        calibration_telemetry,
        load_manifest_clips,
        score_head_variants,
    )
    from ane_weights.types import JOINT_DIM, OUTPUTS, PRED_DIM, VOCAB

    # German "Dr. Müller": English ITN turns "Dr." -> "doctor" (causing a false substitution against "dr"),
    # while German normalization keeps "dr" identical to "dr"!
    wav = tmp_path / "de.wav"
    write_wav_f32(wav, np.zeros(1600, dtype=np.float32))
    manifest = tmp_path / "manifest.json"
    manifest.write_text(
        json.dumps({"clips": [{"id": "de0", "wav": "de.wav", "text": "Dr. Müller", "language": "de"}]}),
        encoding="utf-8",
    )
    loaded = load_manifest_clips(manifest)
    assert loaded[0]["language"] == "de"

    # Build a tiny head that deterministically emits "doctor müller" on frames 0..1.
    # English ITN expands "Dr." -> "doctor" (0 errors), while German keeps "dr" != "doctor" (1 substitution).
    pieces = [f"tok_{i}" for i in range(VOCAB)]
    pieces[10] = "\u2581doctor"
    pieces[11] = "\u2581müller"
    head = TdtHead(
        embed=np.zeros((VOCAB + 1, PRED_DIM), dtype=np.float32),
        lstm_wx=(np.zeros((4 * PRED_DIM, PRED_DIM), dtype=np.float32),) * 2,
        lstm_wh=(np.zeros((4 * PRED_DIM, PRED_DIM), dtype=np.float32),) * 2,
        lstm_b=(np.zeros((4 * PRED_DIM,), dtype=np.float32),) * 2,
        pred_w=np.zeros((JOINT_DIM, PRED_DIM), dtype=np.float32),
        pred_b=np.zeros((JOINT_DIM,), dtype=np.float32),
        out_w=np.zeros((OUTPUTS, JOINT_DIM), dtype=np.float32),
        out_b=np.full((OUTPUTS,), -10.0, dtype=np.float32),
    )
    head.out_w[10, 0] = 20.0  # frame 0 -> "doctor"
    head.out_w[11, 1] = 20.0  # frame 1 -> "müller"
    head.out_b[VOCAB + 2] = 5.0  # duration bin 1 (skip=1)
    enc = np.zeros((2, JOINT_DIM), dtype=np.float32)
    enc[0, 0] = 1.0
    enc[1, 1] = 1.0

    calib_de = CalibrationSet(
        speech_enc=(enc,), speech_refs=("Dr. Müller",), nonspeech_enc=(), speech_languages=("de",)
    )
    calib_en = CalibrationSet(
        speech_enc=(enc,), speech_refs=("Dr. Müller",), nonspeech_enc=(), speech_languages=("en",)
    )
    score_de = score_head_variants(head, pieces, calib_de)[0]
    score_en = score_head_variants(head, pieces, calib_en)[0]
    assert score_de.word_errors == 1 and score_en.word_errors == 0
    tel_de = calibration_telemetry(head, pieces, calib_de)
    assert tel_de["score"]["word_errors"] == 1
    assert tel_de["confusions_ref_to_hyp"] == [{"ref": "dr", "hyp": "doctor", "count": 1}]
