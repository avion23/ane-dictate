"""Tests for CMA-ES, calibration scoring, raw-weights patches and the residual gauge on the MLX reference."""

from __future__ import annotations

import dataclasses
import json
import math
import stat
from pathlib import Path

import numpy as np
import pytest

from ane_weights import calibration, cma_es, raw_weights
from ane_weights.calibration import (
    CalibrationSet,
    TdtHead,
    calibration_telemetry,
    decode_rows,
    score_head,
    score_head_variants,
    score_transcripts,
    strictly_better,
    tokens_to_text,
)
from ane_weights.cma_es import CmaEs, HeadParamSpace, head_objective, minimize, refine_head
from ane_weights.policy import LnGuard, ln_is_guarded
from ane_weights.raw_weights import (
    PatchValidationError,
    apply_patch_op,
    apply_verified_raw_patch,
    build_raw_weights_prompt,
    count_scalars,
    fable_command,
    inspect_control_manifolds,
    invoke_fable,
    parse_and_validate_patch,
)
from ane_weights.types import (
    BLANK_ID,
    HEAD_DIM,
    HEADS,
    JOINT_DIM,
    MAX_SYMBOLS,
    OUTPUTS,
    PRED_DIM,
    VOCAB,
    PatchOpKind,
    StopReason,
)

_DUR1 = VOCAB + 2  # output row of the "advance one frame" duration bin
_BLANK_FEATURE = 600
_WORD_TOKENS = (11, 23, 37, 41, 59)  # token ids of the toy words; token k fires on encoder feature k


def _piece(i: int) -> str:
    """Purely alphabetic word piece for id i, so ASR text normalization leaves it alone."""
    a, b = divmod(i, 26)
    c, a = a % 26, a // 26
    return "▁q" + chr(97 + a % 26) + chr(97 + c) + chr(97 + b) + "x"


_PIECES = [_piece(i) for i in range(VOCAB)]


def _head_weights(rng: np.random.Generator | None = None) -> dict[str, np.ndarray]:
    """Head tensors of a checkpoint: all zero, or random when `rng` is given."""

    def make(shape: tuple[int, ...], scale: float) -> np.ndarray:
        if rng is None:
            return np.zeros(shape, dtype=np.float32)
        return rng.normal(0.0, scale, size=shape).astype(np.float32)

    return {
        "decoder.prediction.embed.weight": make((VOCAB + 1, PRED_DIM), 1.0),
        "decoder.prediction.dec_rnn.lstm.0.Wx": make((4 * PRED_DIM, PRED_DIM), 0.05),
        "decoder.prediction.dec_rnn.lstm.1.Wx": make((4 * PRED_DIM, PRED_DIM), 0.05),
        "decoder.prediction.dec_rnn.lstm.0.Wh": make((4 * PRED_DIM, PRED_DIM), 0.05),
        "decoder.prediction.dec_rnn.lstm.1.Wh": make((4 * PRED_DIM, PRED_DIM), 0.05),
        "decoder.prediction.dec_rnn.lstm.0.bias": make((4 * PRED_DIM,), 0.1),
        "decoder.prediction.dec_rnn.lstm.1.bias": make((4 * PRED_DIM,), 0.1),
        "joint.pred.weight": make((JOINT_DIM, PRED_DIM), 0.05),
        "joint.pred.bias": make((JOINT_DIM,), 0.1),
        "joint.enc.weight": make((JOINT_DIM, 1024), 0.05),
        "joint.enc.bias": make((JOINT_DIM,), 0.1),
        "joint.joint_net.2.weight": make((OUTPUTS, JOINT_DIM), 0.2),
        "joint.joint_net.2.bias": make((OUTPUTS,), 0.5),
    }


def _toy_weights(blank_bias: float = 6.0) -> dict[str, np.ndarray]:
    """A head that reads tokens straight off one-hot encoder features, biased towards <blank>.

    A frame 5 * e_k gives token k the logit 5 and <blank> the logit `blank_bias`; duration is always 1.
    With blank_bias = 6 every frame decodes to blank; any blank bias in (0, 5) transcribes perfectly.
    """
    w = _head_weights()
    out_w = w["joint.joint_net.2.weight"]
    for feat, tok in enumerate(_WORD_TOKENS):
        out_w[tok, feat] = 1.0
    out_w[BLANK_ID, _BLANK_FEATURE] = 1.0
    w["joint.joint_net.2.bias"][BLANK_ID] = blank_bias
    w["joint.joint_net.2.bias"][_DUR1] = 1.0
    return w


def _toy_clip(word_idx: list[int]) -> tuple[np.ndarray, str]:
    """Encoder frames (token, blank, token, blank, ...) and the reference text for a word sequence."""
    enc = np.zeros((2 * len(word_idx), JOINT_DIM), dtype=np.float32)
    for pos, k in enumerate(word_idx):
        enc[2 * pos, k] = 5.0
        enc[2 * pos + 1, _BLANK_FEATURE] = 5.0
    return enc, " ".join(_PIECES[_WORD_TOKENS[k]][1:] for k in word_idx)


def _toy_calib(seqs: list[list[int]], nonspeech_level: float = 0.0) -> CalibrationSet:
    clips = [_toy_clip(seq) for seq in seqs]
    noise = np.zeros((6, JOINT_DIM), dtype=np.float32)
    noise[:, 0] = nonspeech_level
    return CalibrationSet(
        speech_enc=tuple(enc for enc, _ in clips),
        speech_refs=tuple(ref for _, ref in clips),
        nonspeech_enc=(noise,),
    )


def _reference_decoder(weights: dict[str, np.ndarray]):
    """A ParakeetMLX shell carrying only the head, to run the scalar reference `decode_greedy`."""
    from ane_weights.parakeet_ref import ParakeetMLX

    ref = ParakeetMLX.__new__(ParakeetMLX)
    ref.embed_w = weights["decoder.prediction.embed.weight"]
    ref.joint_out_w = weights["joint.joint_net.2.weight"]
    ref.joint_out_b = weights["joint.joint_net.2.bias"]
    ref.lstm_wx = [weights[f"decoder.prediction.dec_rnn.lstm.{i}.Wx"] for i in range(2)]
    ref.lstm_wh = [weights[f"decoder.prediction.dec_rnn.lstm.{i}.Wh"] for i in range(2)]
    ref.lstm_b = [weights[f"decoder.prediction.dec_rnn.lstm.{i}.bias"] for i in range(2)]
    ref.joint_pred_w = weights["joint.pred.weight"]
    ref.joint_pred_b = weights["joint.pred.bias"]
    return ref


# --------------------------------------------------------------------------------------------- CMA-ES


def _sphere(xs: np.ndarray) -> np.ndarray:
    return np.sum(xs * xs, axis=1)


def _rosenbrock(xs: np.ndarray) -> np.ndarray:
    return np.sum(100.0 * (xs[:, 1:] - xs[:, :-1] ** 2) ** 2 + (1.0 - xs[:, :-1]) ** 2, axis=1)


def test_cma_es_strategy_parameters_match_hansen_defaults() -> None:
    es = CmaEs(np.zeros(10), 0.5)
    assert es.popsize == 4 + int(3 * math.log(10)) == 10 and es.mu == 5
    assert math.isclose(float(es.weights.sum()), 1.0) and np.all(np.diff(es.weights) < 0.0)
    assert math.isclose(es.mu_eff, 1.0 / float(np.sum(es.weights**2)))
    assert 0.0 < es.c_sigma < 1.0 and 0.0 < es.c_c < 1.0 and es.c_1 + es.c_mu <= 1.0
    assert math.isclose(es.chi_d, math.sqrt(10) * (1 - 1 / 40 + 1 / 2100))
    for bad in (dict(x0=[], sigma0=1.0), dict(x0=[math.nan], sigma0=1.0), dict(x0=[0.0], sigma0=0.0)):
        with pytest.raises(ValueError):
            CmaEs(**bad)
    with pytest.raises(ValueError):
        CmaEs([0.0, 0.0], 1.0, popsize=3)
    with pytest.raises(RuntimeError):
        es.tell(np.zeros(10))
    es.ask()
    with pytest.raises(ValueError):
        es.tell(np.zeros(9))
    with pytest.raises(ValueError):
        es.tell(np.full(10, math.nan))


def test_cma_es_converges_on_sphere_rosenbrock_and_ill_conditioned_ellipsoid() -> None:
    sphere = minimize(_sphere, np.full(10, 3.0), 1.0, max_evals=20000, f_target=1e-12, seed=1)
    assert sphere.stop_reason is StopReason.F_TARGET and sphere.f_best <= 1e-12
    assert np.max(np.abs(sphere.x_best)) < 1e-5
    assert all(b <= a for a, b in zip(sphere.history, sphere.history[1:], strict=False))  # best-so-far is monotone

    rosen = minimize(_rosenbrock, np.zeros(6), 0.5, max_evals=40000, f_target=1e-10, seed=2)
    assert rosen.stop_reason is StopReason.F_TARGET
    assert np.allclose(rosen.x_best, 1.0, atol=1e-4)

    # Axis scales 1 .. 1e3 (condition 1e6): only an adapted covariance gets there in this budget.
    scales = np.logspace(0.0, 3.0, 8)
    es_evals: list[int] = []

    def ellipsoid(xs: np.ndarray) -> np.ndarray:
        es_evals.append(xs.shape[0])
        return np.sum((xs * scales) ** 2, axis=1)

    ell = minimize(ellipsoid, np.full(8, 1.0), 0.5, max_evals=40000, f_target=1e-10, seed=3)
    assert ell.stop_reason is StopReason.F_TARGET and ell.evaluations == sum(es_evals)

    again = minimize(_rosenbrock, np.zeros(6), 0.5, max_evals=40000, f_target=1e-10, seed=2)
    assert np.array_equal(again.x_best, rosen.x_best) and again.evaluations == rosen.evaluations  # replayable


def test_cma_es_bounds_plateaus_infeasible_points_and_positive_definiteness() -> None:
    seen: list[np.ndarray] = []

    def shifted(xs: np.ndarray) -> np.ndarray:
        seen.append(xs.copy())
        return np.sum((xs - 2.0) ** 2, axis=1)

    res = minimize(shifted, np.zeros(4), 0.5, max_evals=6000, lower=np.full(4, -1.0), upper=np.full(4, 1.0), seed=4)
    assert np.all(np.concatenate(seen) <= 1.0) and np.all(np.concatenate(seen) >= -1.0)  # f only sees the box
    assert np.allclose(res.x_best, 1.0, atol=1e-3) and math.isclose(res.f_best, 4.0, abs_tol=1e-2)

    flat = minimize(lambda xs: np.zeros(xs.shape[0]), np.zeros(5), 1.0, max_evals=100000, seed=5)
    assert flat.stop_reason is StopReason.TOL_FUN and flat.evaluations < 100000

    # +Inf marks infeasible candidates: they rank last and the search still converges in the feasible half.
    def half_plane(xs: np.ndarray) -> np.ndarray:
        return np.where(xs[:, 0] >= 0.0, _sphere(xs - 1.0), math.inf)

    half = minimize(half_plane, np.full(3, 0.5), 0.3, max_evals=20000, f_target=1e-10, seed=6)
    assert half.stop_reason is StopReason.F_TARGET

    with pytest.raises(ValueError):
        minimize(_sphere, np.zeros(3), 1.0, max_evals=3)
    with pytest.raises(ValueError):
        minimize(_sphere, np.zeros(3), 1.0, max_evals=100, lower=np.ones(3), upper=np.zeros(3))
    with pytest.raises(ValueError):
        minimize(lambda xs: np.zeros(2), np.zeros(3), 1.0, max_evals=100)

    # Rank-deficient selection pressure (random fitness, one frozen axis) must not break C: it stays symmetric
    # positive definite and sampling stays finite.
    es = CmaEs(np.zeros(12), 1.0, seed=7)
    rng = np.random.default_rng(8)
    for _ in range(300):
        xs = es.ask()
        es.tell(rng.random(es.popsize) + 1e6 * xs[:, 0] ** 2)
    eig = np.linalg.eigvalsh(es.cov)
    assert np.all(eig > 0.0) and np.allclose(es.cov, es.cov.T) and np.all(np.isfinite(es.ask()))
    assert math.isfinite(es.sigma) and es.sigma > 0.0


# ------------------------------------------------------------------------------- calibration decoding


def test_decode_rows_matches_reference_greedy_decoder_including_symbol_guard() -> None:
    rng = np.random.default_rng(21)
    weights = _head_weights(rng)
    head = TdtHead.from_weights(weights)
    enc = [rng.normal(0.0, 1.0, size=(t, JOINT_DIM)).astype(np.float32) for t in (7, 23, 40, 1)]
    ref = _reference_decoder(weights)

    rows = decode_rows(head, enc, np.arange(len(enc)))
    assert sum(len(r.token_ids) for r in rows) > 10  # the random head does emit tokens
    for clip, row in zip(enc, rows, strict=True):
        tokens, _ = ref.decode_greedy(clip)
        assert tuple(t["id"] for t in tokens) == row.token_ids
        assert tuple(t["end_frame"] for t in tokens) == row.end_frames
        assert sum(row.duration_hist) == row.steps >= row.blank_steps

    # Never blank, always duration 0: only the MAX_SYMBOLS guard advances time.
    stuck = dict(weights)
    stuck_bias = weights["joint.joint_net.2.bias"].copy()
    stuck_bias[BLANK_ID] -= 100.0
    stuck_bias[VOCAB + 1] += 100.0
    stuck["joint.joint_net.2.bias"] = stuck_bias
    (row,) = decode_rows(TdtHead.from_weights(stuck), enc[:1], np.array([0]))
    tokens, _ = _reference_decoder(stuck).decode_greedy(enc[0])
    assert tuple(t["id"] for t in tokens) == row.token_ids
    assert row.forced_advances == enc[0].shape[0] and len(row.token_ids) == MAX_SYMBOLS * enc[0].shape[0]

    assert decode_rows(head, enc, np.array([], dtype=np.int64)) == []
    with pytest.raises(ValueError):
        decode_rows(head, enc, np.array([len(enc)]))
    with pytest.raises(ValueError):
        decode_rows(head, [np.zeros((3, 5), dtype=np.float32)], np.array([0]))
    with pytest.raises(ValueError):
        decode_rows(head, enc, np.array([0]), enc_scale=np.array([math.nan]))


def test_head_param_space_variants_equal_folded_checkpoint() -> None:
    rng = np.random.default_rng(22)
    weights = _head_weights(rng)
    head = TdtHead.from_weights(weights)
    h23 = [rng.normal(0.0, 1.0, size=(t, 1024)).astype(np.float32) for t in (12, 30)]

    def enc_of(w: dict[str, np.ndarray]) -> list[np.ndarray]:
        return [h @ w["joint.enc.weight"].T + w["joint.enc.bias"] for h in h23]

    space = HeadParamSpace(token_ids=(3, 77))
    assert space.dim == 10 and list(space.bias_index[:6]) == [BLANK_ID, *range(VOCAB + 1, VOCAB + 6)]
    x = np.array([0.2, -0.15, -1.0, 0.5, -0.5, 0.3, 0.0, 0.1, 2.0, -2.0])
    enc_scale, pred_scale, out_bias = space.unpack(np.stack([np.zeros(10), x]), head.out_b)
    assert np.array_equal(out_bias[0], head.out_b) and enc_scale[0] == pred_scale[0] == 1.0
    variant_rows = decode_rows(
        head, enc_of(weights), np.array([0, 1, 0, 1]),
        enc_scale=np.repeat(enc_scale, 2), pred_scale=np.repeat(pred_scale, 2), out_bias=np.repeat(out_bias, 2, 0),
    )  # fmt: skip

    folded = space.apply(weights, x)
    assert folded is not weights and folded["decoder.prediction.embed.weight"] is weights[
        "decoder.prediction.embed.weight"
    ]
    assert np.allclose(folded["joint.enc.bias"], weights["joint.enc.bias"] * math.exp(0.2))
    assert folded["joint.joint_net.2.bias"][77] == pytest.approx(weights["joint.joint_net.2.bias"][77] - 2.0)
    folded_rows = decode_rows(TdtHead.from_weights(folded), enc_of(folded), np.array([0, 1]))
    base_rows = decode_rows(head, enc_of(weights), np.array([0, 1]))
    assert [r.token_ids for r in variant_rows[:2]] == [r.token_ids for r in base_rows]
    assert [r.token_ids for r in variant_rows[2:]] == [r.token_ids for r in folded_rows]
    assert [r.token_ids for r in folded_rows] != [r.token_ids for r in base_rows]  # x does change the decode
    identity = space.apply(weights, np.zeros(10))
    assert all(np.array_equal(identity[k], weights[k]) for k in weights)

    with pytest.raises(ValueError):
        HeadParamSpace(token_ids=(1, 1))
    with pytest.raises(ValueError):
        HeadParamSpace(token_ids=(VOCAB,))
    with pytest.raises(ValueError):
        HeadParamSpace(token_ids=tuple(range(cma_es.MAX_HEAD_DIM)))
    assert HeadParamSpace(token_ids=tuple(range(cma_es.MAX_HEAD_DIM - 8))).dim == cma_es.MAX_HEAD_DIM


def test_score_transcripts_counts_words_punctuation_and_nonspeech() -> None:
    score = score_transcripts(
        ["The cache is warm.", "Is it done?", "Yes, it is."],
        ["The cash is warm.", "Is it done.", "Yes it is. Really."],
        [0, 2],
    )
    assert (score.substitutions, score.deletions, score.insertions) == (1, 0, 1)
    assert score.ref_words == 10 and score.exact_clips == 1 and score.clips == 3
    assert (score.punct_ref, score.punct_hyp) == (4, 4)
    assert score.punct_abs_diff == 4  # '?'->'.' is two count mismatches, the lost ',' and the extra '.' one each
    assert score.nonspeech_tokens == 2 and score.nonspeech_clips == 2
    assert score.loss == pytest.approx((2 + 0.5 * 4) / 10)
    assert score.to_dict()["wer_pct"] == 20.0
    # No deletion: the selection loss is the loss. The norm_* names are the normalized-word counts themselves.
    assert score.selection_loss == score.loss
    assert (score.norm_word_errors, score.norm_ref_words, score.norm_wer_pct) == (2, 10, 20.0)
    as_dict = score.to_dict()
    assert (as_dict["norm_word_errors"], as_dict["norm_ref_words"], as_dict["norm_wer_pct"]) == (2, 10, 20.0)
    assert as_dict["selection_loss"] == as_dict["loss"]

    perfect = score_transcripts(["a b"], ["a b"], [0])
    assert perfect.loss == 0.0 and not strictly_better(perfect, perfect)
    worse = score_transcripts(["a b"], ["a"], [0])
    assert strictly_better(perfect, worse) and not strictly_better(worse, perfect)
    noisy = score_transcripts(["a b"], ["a b"], [1])
    assert not strictly_better(noisy, worse)  # lower loss never excuses a non-speech token
    # From a checkpoint that already hallucinates the rule is Pareto dominance: neither side may get worse.
    noisier = score_transcripts(["a b"], ["a b"], [3])
    assert strictly_better(noisy, noisier) and strictly_better(perfect, noisier)
    assert not strictly_better(noisier, noisy) and not strictly_better(noisy, noisy)
    assert not strictly_better(score_transcripts(["a b"], ["a"], [0]), noisier)  # silence bought with a deletion
    assert strictly_better(noisy, score_transcripts(["a b"], ["a"], [1]))  # speech gain, non-speech unchanged
    assert not strictly_better(noisier, score_transcripts(["a b"], ["a"], [1]))  # speech gain, more non-speech
    with pytest.raises(ValueError):
        score_transcripts(["a"], [], [])
    with pytest.raises(ValueError):
        CalibrationSet(speech_enc=(), speech_refs=(), nonspeech_enc=())


def test_selection_loss_charges_deletions_and_normalizes_numbers() -> None:
    ref = ["alpha beta gamma delta"]
    sub = score_transcripts(ref, ["alpha beta gamma omega"], [0])
    dele = score_transcripts(ref, ["alpha beta gamma"], [0])
    ins = score_transcripts(ref, ["alpha beta gamma delta omega"], [0])
    assert (sub.substitutions, dele.deletions, ins.insertions) == (1, 1, 1)
    # One word error each: equal loss and equal normalized WER, but the deletion costs 1.25 at selection.
    assert sub.loss == dele.loss == ins.loss == 0.25 and sub.norm_wer_pct == dele.norm_wer_pct == 25.0
    assert sub.selection_loss == ins.selection_loss == 0.25
    assert dele.selection_loss == (1 + calibration.DELETION_EXTRA_WEIGHT) / 4 == 0.3125
    assert strictly_better(sub, dele) and not strictly_better(dele, sub)  # mishearing beats going quiet
    assert not strictly_better(sub, ins) and not strictly_better(ins, sub)

    # selection_loss >= loss, with equality iff nothing was deleted, and it is monotone in every count.
    base = dict(clips=1, exact_clips=0, ref_words=8, punct_ref=0, punct_hyp=0, nonspeech_clips=0, nonspeech_tokens=0)
    grid = [
        calibration.CalibScore(substitutions=s, deletions=d, insertions=i, punct_abs_diff=p, **base)
        for s in range(3) for d in range(3) for i in range(3) for p in range(3)
    ]  # fmt: skip
    for sc in grid:
        assert sc.selection_loss >= sc.loss and (sc.selection_loss == sc.loss) == (sc.deletions == 0)
        assert sc.selection_loss == (sc.word_errors + 0.25 * sc.deletions + 0.5 * sc.punct_abs_diff) / 8
        for field in ("substitutions", "deletions", "insertions", "punct_abs_diff"):
            more = dataclasses.replace(sc, **{field: getattr(sc, field) + 1})
            assert more.selection_loss > sc.selection_loss and more.loss > sc.loss
    empty = dataclasses.replace(grid[0], ref_words=0, insertions=2)
    assert empty.selection_loss == empty.loss == 2.0 and empty.norm_wer_pct == 200.0  # no reference word: per 1

    # Word counts are taken after ASR normalization: a digit string and its spoken form are the same words,
    # a dropped number is a deletion in norm_word_errors.
    spoken = score_transcripts(["Call 42 people at 8:45 a.m."], ["call forty two people at 8:45 AM"], [])
    assert spoken.norm_word_errors == 0 and spoken.exact_clips == 1
    dropped = score_transcripts(["Call 42 people now."], ["Call people now."], [])
    assert dropped.deletions == dropped.norm_word_errors == 2 and dropped.norm_ref_words == 5
    assert dropped.norm_wer_pct == 40.0 and dropped.to_dict()["norm_wer_pct"] == 40.0


def test_toy_head_scores_and_telemetry() -> None:
    calib = _toy_calib([[0, 1, 2], [3, 4], [2, 2, 0, 1]])
    silent = score_head(TdtHead.from_weights(_toy_weights(6.0)), _PIECES, calib)
    assert silent.deletions == silent.ref_words == 9 and silent.nonspeech_tokens == 0
    good_head = TdtHead.from_weights(_toy_weights(3.0))
    good = score_head(good_head, _PIECES, calib)
    assert good.word_errors == 0 and good.exact_clips == 3 and strictly_better(good, silent)
    rows = decode_rows(good_head, calib.enc, np.arange(4))
    assert tokens_to_text(_PIECES, rows[0]) == calib.speech_refs[0] and rows[3].token_ids == ()

    tel = calibration_telemetry(TdtHead.from_weights(_toy_weights(6.0)), _PIECES, calib)
    assert tel["blank_step_rate"] == 1.0 and tel["tokens_per_frame"] == 0.0
    assert tel["duration_hist"] == {"0": 0, "1": 18, "2": 0, "3": 0, "4": 0} and tel["frames"] == 18
    assert tel["confusions_ref_to_hyp"][0]["hyp"] == "" and tel["score"]["deletions"] == 9
    json.dumps(tel)

    variants = score_head_variants(
        good_head, _PIECES, calib, enc_scale=np.array([1.0, 0.5]), pred_scale=np.array([1.0, 1.0])
    )
    assert variants[0] == good and variants[1].deletions == 9  # 2.5 < blank bias 3: halving enc silences it


def test_cma_es_refines_mock_head_and_reverts_without_validation_gain() -> None:
    weights = _toy_weights(6.0)
    head = TdtHead.from_weights(weights)
    fit = _toy_calib([[0, 1, 2], [3, 4, 0], [1, 1, 3]])
    val = _toy_calib([[4, 2], [0, 3, 1, 2]])
    # The toy head needs <blank> moved by about -3 logits, far outside the production box: widen it explicitly.
    space = HeadParamSpace(
        token_ids=(_WORD_TOKENS[0], _WORD_TOKENS[1]), max_abs_blank=3.0, max_abs_duration=3.0, max_abs_token=3.0
    )

    objective = head_objective(space, head, _PIECES, fit)
    f0, f_fix = objective(np.stack([np.zeros(space.dim), np.eye(space.dim)[2] * -2.0]))
    # blank -2 is a solution; x = 0 deletes every word, and a deleted word costs 1.25 at selection.
    assert f0 == pytest.approx(1.0 + calibration.DELETION_EXTRA_WEIGHT) and f_fix < 1e-3

    out = refine_head(space, head, _PIECES, fit, val, max_evals=400, sigma0=0.5, seed=11)
    assert out.committed and out.val_before.deletions == 6 and out.val_after.loss == 0.0
    assert out.fit_after.loss == 0.0 and out.val_after.nonspeech_tokens == 0
    assert np.all(np.abs(out.x) <= space.upper + 1e-12)
    # Folding x into the checkpoint also scales joint.enc, i.e. the encoder outputs the folded head reads.
    refined = space.apply(weights, out.x)
    s_enc = np.float32(math.exp(out.x[0]))
    val_folded = CalibrationSet(
        speech_enc=tuple(e * s_enc for e in val.speech_enc),
        speech_refs=val.speech_refs,
        nonspeech_enc=tuple(e * s_enc for e in val.nonspeech_enc),
    )
    assert score_head(TdtHead.from_weights(refined), _PIECES, val_folded) == out.val_after
    report = out.to_dict(space, _PIECES)
    assert report["committed"] and set(report["x"]) >= {"log_s_enc", "blank", "duration:4"}
    json.dumps(report)

    # Non-speech frames that look almost like a token: the penalty keeps the solution away from hallucinating.
    hot = _toy_calib([[0, 1, 2], [3, 4, 0]], nonspeech_level=4.5)
    safe = refine_head(space, head, _PIECES, hot, hot, max_evals=600, sigma0=0.5, seed=12)
    assert safe.committed and safe.val_after.nonspeech_tokens == 0 and safe.val_after.loss == 0.0

    # A head that is already perfect on validation cannot be strictly improved: nothing is committed.
    already = TdtHead.from_weights(_toy_weights(3.0))
    kept = refine_head(space, already, _PIECES, fit, val, max_evals=60, sigma0=0.5, seed=13)
    assert not kept.committed and np.array_equal(kept.x, np.zeros(space.dim))


def test_program_tdt_head_bos_shield_orthogonality() -> None:
    weights = _toy_weights(1.32)
    h_dim = weights["joint.pred.weight"].shape[0]
    e_dim = weights["decoder.prediction.embed.weight"].shape[1]
    rng = np.random.default_rng(7)
    weights["decoder.prediction.embed.weight"][:64] = rng.normal(0.0, 1.0, (64, e_dim)).astype(np.float32)
    weights["joint.pred.weight"] = np.eye(h_dim, dtype=np.float32)
    weights["joint.pred.bias"] = np.full(h_dim, 0.5, dtype=np.float32)
    for layer_idx in range(2):
        in_d = e_dim if layer_idx == 0 else h_dim
        weights[f"decoder.prediction.dec_rnn.lstm.{layer_idx}.Wx"] = rng.normal(0.0, 0.35, (4 * h_dim, in_d)).astype(
            np.float32
        )
        weights[f"decoder.prediction.dec_rnn.lstm.{layer_idx}.Wh"] = rng.normal(0.0, 0.15, (4 * h_dim, h_dim)).astype(
            np.float32
        )
        weights[f"decoder.prediction.dec_rnn.lstm.{layer_idx}.bias"] = rng.normal(0.3, 0.25, (4 * h_dim,)).astype(
            np.float32
        )
    out, metrics = raw_weights.program_tdt_head_bos_shield(
        weights,
        _PIECES,
        pred_log_scale=-0.05,
        blank_delta=0.02,
        bos_shield=0.18,
        terminal_punct_delta=0.09,
        lexical_probe_count=32,
        lexical_svd_rank=2,
    )
    assert out["joint.joint_net.2.weight"].shape == weights["joint.joint_net.2.weight"].shape
    assert metrics["bos_blank_logit_gain"] > metrics["open_tail_blank_logit_shift"]
    assert abs(metrics["lexical_projection_mean"]) < 0.25



def test_head_param_space_default_box_bounds_every_coordinate() -> None:
    space = HeadParamSpace(token_ids=(_WORD_TOKENS[0], _WORD_TOKENS[1]))
    assert (space.max_abs_blank, space.max_abs_duration, space.max_abs_token) == (0.15, 0.35, 0.75)
    assert (cma_es.DEFAULT_MAX_ABS_BLANK, cma_es.DEFAULT_MAX_ABS_DURATION, cma_es.DEFAULT_MAX_ABS_TOKEN) == (
        0.15, 0.35, 0.75,
    )  # fmt: skip
    assert space.upper.tolist() == [0.25, 0.25, 0.15, 0.35, 0.35, 0.35, 0.35, 0.35, 0.75, 0.75]
    assert space.upper.shape == (space.dim,) == space.sigma_scale.shape
    # One sigma is the same fraction of every coordinate's bound, so the search box is a cube in z = x / scale.
    assert np.allclose(space.upper / space.sigma_scale, 0.75) and space.sigma_scale.max() == 1.0
    custom = HeadParamSpace(max_log_scale=0.1, max_abs_blank=0.2, max_abs_duration=0.3, max_abs_token=9.0)
    assert custom.upper.tolist() == [0.1, 0.1, 0.2, 0.3, 0.3, 0.3, 0.3, 0.3]
    for field in ("max_log_scale", "max_abs_blank", "max_abs_duration", "max_abs_token"):
        for bad in (0.0, -0.1, math.inf, math.nan):
            with pytest.raises(ValueError):
                HeadParamSpace(**{field: bad})

    # A head whose <blank> sits 4 logits above every token: the best the default box allows is a token logit of
    # 5 * e^0.25 + 0.75 = 7.17 against a blank of 9 - 0.15 = 8.85. CMA-ES cannot leave the box, so every point it
    # evaluates and the one it returns are inside it, validation does not improve, and nothing is committed.
    head = TdtHead.from_weights(_toy_weights(9.0))
    fit = _toy_calib([[0, 1, 2], [3, 4, 0], [1, 1, 3]])
    val = _toy_calib([[4, 2], [0, 3, 1, 2]])
    seen: list[np.ndarray] = []
    real_unpack = HeadParamSpace.unpack

    def recording_unpack(
        self: HeadParamSpace, xs: np.ndarray, base_bias: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        seen.append(np.array(xs, dtype=np.float64).reshape(-1, self.dim))
        return real_unpack(self, xs, base_bias)

    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(HeadParamSpace, "unpack", recording_unpack)
        boxed = refine_head(space, head, _PIECES, fit, val, max_evals=300, sigma0=0.5, seed=11)
    evaluated = np.concatenate(seen, axis=0)
    assert evaluated.shape[0] >= 300 and np.all(np.abs(evaluated) <= space.upper + 1e-12)
    assert np.max(np.abs(evaluated[:, 2])) == pytest.approx(0.15)  # the search did press against the blank bound
    assert np.all(np.abs(boxed.cma.x_best * space.sigma_scale) <= space.upper + 1e-12)
    assert not boxed.committed and np.array_equal(boxed.x, np.zeros(space.dim))
    assert boxed.val_after.deletions == boxed.val_before.deletions == 6
    report = boxed.to_dict(space, _PIECES)
    assert report["max_abs_x"]["blank"] == 0.15 and report["max_abs_x"]["duration:0"] == 0.35
    assert report["max_abs_x"]["log_s_enc"] == 0.25 and max(report["max_abs_x"].values()) == 0.75
    assert report["val_after"]["norm_wer_pct"] == 100.0


def test_refine_head_commit_guard_rejects_norm_wer_regression_and_nonspeech(monkeypatch: pytest.MonkeyPatch) -> None:
    """The commit rule on the validation split, driven by scripted scores: the search itself is not under test."""
    space = HeadParamSpace(token_ids=())
    head = TdtHead.from_weights(_toy_weights(6.0))
    fit = _toy_calib([[0, 1, 2]])
    val = _toy_calib([[3, 4]])

    def score(subs: int = 0, dels: int = 0, ins: int = 0, punct: int = 0, nonspeech: int = 0) -> calibration.CalibScore:
        return calibration.CalibScore(
            clips=4, exact_clips=0, ref_words=40, substitutions=subs, deletions=dels, insertions=ins,
            punct_ref=8, punct_hyp=8, punct_abs_diff=punct, nonspeech_clips=2, nonspeech_tokens=nonspeech,
        )  # fmt: skip

    def outcome(
        val_before: calibration.CalibScore,
        val_after: calibration.CalibScore,
        fit_before: calibration.CalibScore | None = None,
        fit_after: calibration.CalibScore | None = None,
    ) -> cma_es.HeadRefinement:
        fit_pair = [fit_before or score(subs=4), fit_after or score(subs=1)]
        before_after = iter([fit_pair, [val_before, val_after]])  # refine_head scores fit first, then val

        def scripted(_head: TdtHead, _pieces: list[str], _calib: CalibrationSet, **variants: np.ndarray) -> list:
            n = int(np.asarray(variants["enc_scale"]).shape[0])
            # A CMA-ES generation (10 candidates) sees a flat objective; the two (x = 0, x_best) calls are scripted.
            return next(before_after) if n == 2 else [fit_pair[0]] * n

        monkeypatch.setattr(cma_es, "score_head_variants", scripted)
        result = refine_head(space, head, _PIECES, fit, val, max_evals=10, sigma0=0.1, seed=0)
        assert (result.fit_before, result.fit_after) == tuple(fit_pair)
        assert (result.val_before, result.val_after) == (val_before, val_after)
        return result

    # Fewer word errors, nothing else moves: commit.
    good = outcome(score(subs=4), score(subs=2))
    assert good.committed and np.all(np.abs(good.x) <= space.upper + 1e-12)
    # Selection loss falls (4 punctuation mismatches fixed = 2.0) but one more word is wrong: norm WER regressed.
    punct_for_words = outcome(score(subs=4, punct=4), score(subs=5, punct=0))
    assert strictly_better(punct_for_words.val_after, punct_for_words.val_before)
    assert punct_for_words.val_after.norm_wer_pct > punct_for_words.val_before.norm_wer_pct
    assert not punct_for_words.committed and np.array_equal(punct_for_words.x, np.zeros(space.dim))
    # Equal norm WER with a real selection gain (a deletion became a substitution) is allowed.
    less_quiet = outcome(score(subs=2, dels=2), score(subs=3, dels=1))
    assert less_quiet.val_after.norm_wer_pct == less_quiet.val_before.norm_wer_pct and less_quiet.committed
    # The reverse trade, same norm WER, is a selection regression: no commit.
    assert not outcome(score(subs=3, dels=1), score(subs=2, dels=2)).committed
    # A Pareto repair that still leaves non-speech tokens is not good enough for a CMA-ES commit.
    still_noisy = outcome(score(subs=4, nonspeech=3), score(subs=2, nonspeech=1))
    assert strictly_better(still_noisy.val_after, still_noisy.val_before) and not still_noisy.committed
    assert outcome(score(subs=4, nonspeech=3), score(subs=2, nonspeech=0)).committed
    # Validation holds but the fit split itself got no better: no commit.
    assert not outcome(score(subs=4), score(subs=2), fit_before=score(subs=1), fit_after=score(subs=1)).committed


# ------------------------------------------------------------------------------------- raw-weights patches


def _tok(k: int) -> str:
    return "token:" + _PIECES[_WORD_TOKENS[k]]


def test_patch_schema_accepts_valid_and_rejects_everything_else() -> None:
    reply = (
        "Here is the patch:\n```json\n"
        + json.dumps(
            {
                "rationale": "blank dominates",
                "ops": [
                    {"op": "add_bias", "target": "blank", "delta": -1.5},
                    {"op": "add_bias", "target": "duration:4", "delta": 0.25},
                    {"op": "scale_row", "target": _tok(1), "factor": 1.1},
                    {"op": "scale_pos_bias_u", "layer": 23, "head": 7, "factor": 0.95},
                    {"op": "scale_pos_bias_v", "layer": 23, "head": 7, "factor": 0.95},
                ],
            },
            ensure_ascii=False,
        )
        + "\n```\nDone."
    )
    patch = parse_and_validate_patch(reply, _PIECES, n_layers=24)
    assert [op.kind for op in patch.ops] == [
        PatchOpKind.ADD_BIAS,
        PatchOpKind.ADD_BIAS,
        PatchOpKind.SCALE_ROW,
        PatchOpKind.SCALE_POS_BIAS_U,
        PatchOpKind.SCALE_POS_BIAS_V,
    ]
    assert patch.ops[0].index == (BLANK_ID,) and patch.ops[1].index == (VOCAB + 5,)
    assert patch.ops[2].index == (_WORD_TOKENS[1],) and patch.ops[3].index == (23, 7)
    assert [raw_weights.op_touches_encoder(op) for op in patch.ops] == [False, False, False, True, True]
    assert parse_and_validate_patch({"rationale": "", "ops": []}, _PIECES, n_layers=24).ops == ()

    def bad(ops: object, **extra: object) -> None:
        with pytest.raises(PatchValidationError):
            parse_and_validate_patch({"rationale": "r", "ops": ops, **extra}, _PIECES, n_layers=24)

    bad([{"op": "set_weight", "target": "blank", "delta": 0.1}])  # op outside the vocabulary
    bad([{"op": "add_bias", "target": "blank", "delta": 0.1, "tensor": "x"}])  # extra key
    bad([{"op": "add_bias", "target": "blank"}])  # missing key
    bad([{"op": "add_bias", "target": "blank", "delta": 2.5}])  # out of range
    bad([{"op": "add_bias", "target": "blank", "delta": math.nan}])
    bad([{"op": "add_bias", "target": "blank", "delta": "0.1"}])  # string, not a number
    bad([{"op": "add_bias", "target": "blank", "delta": True}])
    bad([{"op": "add_bias", "target": "token:nosuchpiece", "delta": 0.1}])
    bad([{"op": "add_bias", "target": "duration:5", "delta": 0.1}])
    bad([{"op": "add_bias", "target": "duration:-1", "delta": 0.1}])
    bad([{"op": "add_bias", "target": 8192, "delta": 0.1}])
    bad([{"op": "scale_row", "target": "blank", "factor": 1.3}])
    bad([{"op": "scale_row", "target": "blank", "factor": 0.0}])
    bad([{"op": "scale_pos_bias_u", "layer": 24, "head": 0, "factor": 1.0}])
    bad([{"op": "scale_pos_bias_u", "layer": 0, "head": HEADS, "factor": 1.0}])
    bad([{"op": "scale_pos_bias_u", "layer": 0.0, "head": 0, "factor": 1.0}])
    bad([{"op": "scale_pos_bias_v", "layer": 0, "head": 0, "factor": 1.2}])
    bad([{"op": "add_bias", "target": "blank", "delta": 0.1}] * 2)  # duplicate target
    bad([{"op": "add_bias", "target": _tok(0), "delta": 0.01}] * (raw_weights.MAX_PATCH_OPS + 1))
    bad(["add_bias"])
    bad({"op": "add_bias"})
    bad([], weights="dump")  # extra top-level key
    for text in ("no json here", "{broken", "[1, 2, 3]", ""):
        with pytest.raises(PatchValidationError):
            parse_and_validate_patch(text, _PIECES, n_layers=24)
    with pytest.raises(PatchValidationError):
        parse_and_validate_patch({"ops": []}, _PIECES, n_layers=24)
    with pytest.raises(PatchValidationError):
        parse_and_validate_patch({"rationale": 3, "ops": []}, _PIECES, n_layers=24)


def test_apply_patch_op_edits_one_tensor_and_never_mutates_the_input() -> None:
    weights = _toy_weights()
    weights["encoder.layers.2.self_attn.pos_bias_u"] = np.ones((HEADS, HEAD_DIM), dtype=np.float32)
    weights["encoder.layers.2.self_attn.pos_bias_v"] = np.ones((HEADS, HEAD_DIM), dtype=np.float32)
    snap = {k: v.copy() for k, v in weights.items()}
    patch = parse_and_validate_patch(
        {
            "rationale": "",
            "ops": [
                {"op": "add_bias", "target": "blank", "delta": -1.5},
                {"op": "scale_row", "target": "blank", "factor": 1.25},
                {"op": "scale_pos_bias_u", "layer": 2, "head": 3, "factor": 0.9},
                {"op": "scale_pos_bias_v", "layer": 2, "head": 0, "factor": 1.1},
            ],
        },
        _PIECES,
        n_layers=24,
    )
    changed_keys = (
        "joint.joint_net.2.bias",
        "joint.joint_net.2.weight",
        "encoder.layers.2.self_attn.pos_bias_u",
        "encoder.layers.2.self_attn.pos_bias_v",
    )
    for op, key in zip(patch.ops, changed_keys, strict=True):
        out = apply_patch_op(weights, op)
        assert [k for k in out if out[k] is not weights[k]] == [key]
        assert all(np.array_equal(weights[k], v) for k, v in snap.items())
    out = apply_patch_op(weights, patch.ops[0])
    assert out["joint.joint_net.2.bias"][BLANK_ID] == pytest.approx(4.5)
    out = apply_patch_op(weights, patch.ops[1])
    assert out["joint.joint_net.2.weight"][BLANK_ID, _BLANK_FEATURE] == pytest.approx(1.25)
    out = apply_patch_op(weights, patch.ops[2])["encoder.layers.2.self_attn.pos_bias_u"]
    assert np.allclose(out[3], 0.9) and np.all(np.delete(out, 3, axis=0) == 1.0)


def test_apply_verified_raw_patch_commits_only_strict_improvements() -> None:
    weights = _toy_weights(6.0)
    calib = _toy_calib([[0, 1, 2], [3, 4], [2, 0]], nonspeech_level=4.5)

    def run(ops: list[dict[str, object]]) -> raw_weights.PatchOutcome:
        patch = parse_and_validate_patch({"rationale": "t", "ops": ops}, _PIECES, n_layers=24)
        return apply_verified_raw_patch(weights, _PIECES, patch, [], [], calib=calib)

    # blank -2.0 would fix every word but lets the 4.5 non-speech frame through (4.5 > 6 - 2): rejected.
    loud = run([{"op": "add_bias", "target": "blank", "delta": -2.0}])
    assert loud.weights is weights and loud.committed_ops == 0
    assert loud.op_results[0]["nonspeech_tokens_after"] > 0 and loud.op_results[0]["loss_after"] == 0.0

    # blank -1.2 fixes the words and keeps non-speech silent: committed. Around it: an op that changes nothing,
    # an op with no gain on top of the fix, and a harmful one.
    outcome = run(
        [
            {"op": "scale_row", "target": "blank", "factor": 1.25},
            {"op": "add_bias", "target": "blank", "delta": -1.2},
            {"op": "add_bias", "target": _tok(4), "delta": 0.5},
            {"op": "add_bias", "target": "duration:0", "delta": 2.0},
        ]
    )
    assert [r["committed"] for r in outcome.op_results] == [False, True, False, False]
    assert outcome.op_results[2]["loss_after"] == outcome.op_results[2]["loss_before"] == 0.0  # no gain, no commit
    assert outcome.op_results[3]["loss_after"] > 0.0  # duration 0 repeats tokens: a regression, reverted
    assert outcome.committed_ops == 1 and outcome.before.deletions == 7 and outcome.after.loss == 0.0
    assert outcome.weights is not weights
    assert outcome.weights["joint.joint_net.2.bias"][BLANK_ID] == pytest.approx(4.8)
    assert outcome.weights["joint.joint_net.2.weight"] is weights["joint.joint_net.2.weight"]
    assert weights["joint.joint_net.2.bias"][BLANK_ID] == 6.0
    assert score_head(TdtHead.from_weights(outcome.weights), _PIECES, calib) == outcome.after
    json.dumps(outcome.to_dict())

    # Only regressions and non-improvements: the very same dict comes back.
    reverted = run(
        [
            {"op": "add_bias", "target": "blank", "delta": 1.0},
            {"op": "add_bias", "target": "duration:0", "delta": 2.0},
            {"op": "add_bias", "target": _tok(0), "delta": 0.5},
        ]
    )
    assert reverted.weights is weights and reverted.committed_ops == 0 and reverted.after == reverted.before
    assert run([]).weights is weights


def test_apply_verified_raw_patch_reencodes_after_encoder_ops(monkeypatch: pytest.MonkeyPatch) -> None:
    weights = _toy_weights(6.0)
    weights["encoder.layers.0.self_attn.pos_bias_u"] = np.ones((HEADS, HEAD_DIM), dtype=np.float32)
    broken = _toy_calib([[0, 1]])
    fixed_enc = tuple(e * np.float32(1.5) for e in broken.speech_enc)  # 7.5 > blank bias 6: words come through
    calls: list[float] = []

    def fake_build(
        w: dict[str, np.ndarray], speech: object, nonspeech: object, *, ane_ln: LnGuard | None = None
    ) -> CalibrationSet:
        assert ane_ln is LnGuard.L0_ONLY
        scale = float(w["encoder.layers.0.self_attn.pos_bias_u"][0, 0])
        calls.append(scale)
        if scale == 1.0:
            return broken
        return CalibrationSet(speech_enc=fixed_enc, speech_refs=broken.speech_refs, nonspeech_enc=broken.nonspeech_enc)

    monkeypatch.setattr(raw_weights, "build_calibration_set", fake_build)
    patch = parse_and_validate_patch(
        {
            "rationale": "",
            "ops": [
                {"op": "add_bias", "target": _tok(4), "delta": 0.1},
                {"op": "scale_pos_bias_u", "layer": 0, "head": 0, "factor": 1.1},
            ],
        },
        _PIECES,
        n_layers=1,
    )
    outcome = apply_verified_raw_patch(weights, _PIECES, patch, [], [], ane_ln=LnGuard.L0_ONLY)
    assert calls == [1.0, pytest.approx(1.1)]  # once for the baseline, once for the encoder op; none for the bias
    assert [r["committed"] for r in outcome.op_results] == [False, True] and outcome.after.loss == 0.0


def test_inspect_control_manifolds_prompt_budget_and_fake_fable(tmp_path: Path) -> None:
    rng = np.random.default_rng(31)
    weights = _head_weights(rng)
    for layer in range(2):
        p = f"encoder.layers.{layer}."
        weights[p + "conv.depthwise_conv.weight"] = rng.normal(0.0, 0.1, (1024, 9, 1)).astype(np.float32)
        weights[p + "self_attn.pos_bias_u"] = rng.normal(0.0, 0.1, (HEADS, HEAD_DIM)).astype(np.float32)
        weights[p + "self_attn.pos_bias_v"] = rng.normal(0.0, 0.1, (HEADS, HEAD_DIM)).astype(np.float32)
    pieces = list(_PIECES)
    pieces[100], pieces[200], pieces[300] = "▁and", "▁an", "."
    snap = {k: v.copy() for k, v in weights.items()}
    telemetry = calibration_telemetry(TdtHead.from_weights(_toy_weights(6.0)), _PIECES, _toy_calib([[0, 1]]))

    manifolds = inspect_control_manifolds(weights, pieces, profile_layers=(0, 1), telemetry=telemetry)
    assert all(np.array_equal(weights[k], v) for k, v in snap.items())
    tdt = manifolds["tdt_head"]
    assert tdt["blank_bias"] == pytest.approx(float(weights["joint.joint_net.2.bias"][BLANK_ID]), rel=1e-3)
    assert set(tdt["duration_bias"]) == {"0", "1", "2", "3", "4"} and len(tdt["row_l2_norm"]) == 6
    assert tdt["calibration"] is telemetry
    vocab = manifolds["vocab_subset"]
    assert set(vocab["tokens"]) == {"▁and", "▁an", "."} and vocab["tokens"]["."]["id"] == 300
    assert "▁ANE" in vocab["missing_pieces"] and [p["a"] for p in vocab["pair_cosine"]] == ["▁an"]
    enc = manifolds["encoder_profiles"]
    assert len(enc["layer_1"]["dw_mean_abs_tap"]) == 9 and len(enc["layer_0"]["pos_bias_v_head_l2"]) == HEADS
    with pytest.raises(ValueError):
        inspect_control_manifolds(weights, pieces, profile_layers=(5,))

    n = count_scalars(manifolds)
    assert 50 <= n <= raw_weights.DEFAULT_PROMPT_SCALAR_BUDGET
    assert count_scalars({"a": [1, 2.5, True, "x", None], "b": {"c": (3,)}}) == 3
    prompt = build_raw_weights_prompt(manifolds)
    assert "CONTROL_SLICES = {" in prompt and '"add_bias"' in prompt and "▁and" in prompt
    assert len(prompt) < 12000  # a few hundred scalars, never a weight dump
    with pytest.raises(ValueError, match="budget"):
        build_raw_weights_prompt(manifolds, max_scalars=n - 1)

    fake = tmp_path / "claude"
    fake.write_text(
        "#!/bin/sh\n"
        'if [ "$7" = "fail" ]; then echo boom >&2; exit 3; fi\n'
        'printf "%s\\n" "$@" > "$0.argv"\n'
        'printf \'{"rationale": "%s|%s|%s", "ops": []}\' '
        '"$CLAUDE_CODE_EXPERIMENTAL_CODE_MODE" "$DISABLE_AUTOUPDATER" "$#"\n',
        encoding="utf-8",
    )
    fake.chmod(fake.stat().st_mode | stat.S_IXUSR)
    reply = invoke_fable("hello", claude_bin=str(fake))
    patch = parse_and_validate_patch(reply, pieces, n_layers=2)
    assert patch.rationale == "1|1|7" and patch.ops == ()  # both env switches set, seven arguments
    # The local stand-in received exactly the argv of fable_command, settings JSON included as one argument.
    assert (tmp_path / "claude.argv").read_text(encoding="utf-8").splitlines() == fable_command("hello")[1:]
    with pytest.raises(RuntimeError, match="boom"):
        invoke_fable("fail", claude_bin=str(fake))


def test_fable_command_enables_code_mode_through_settings() -> None:
    cmd = fable_command("the prompt")
    assert cmd == [
        "claude",
        "--dangerously-skip-permissions",
        "--settings",
        '{"env": {"CLAUDE_CODE_EXPERIMENTAL_CODE_MODE": "1"}}',
        "--model",
        raw_weights.FABLE_MODEL,
        "-p",
        "the prompt",
    ]
    # --settings carries the switch `claude -p` ignores as a bare environment variable; the value is one argv
    # element of valid JSON, and the process environment keeps the same switch plus the updater opt-out.
    settings = json.loads(cmd[cmd.index("--settings") + 1])
    assert settings == raw_weights.FABLE_SETTINGS == {"env": {"CLAUDE_CODE_EXPERIMENTAL_CODE_MODE": "1"}}
    assert raw_weights.FABLE_ENV == {"CLAUDE_CODE_EXPERIMENTAL_CODE_MODE": "1", "DISABLE_AUTOUPDATER": "1"}
    assert cmd.index("--settings") < cmd.index("-p") == len(cmd) - 2  # the prompt is the last argument, verbatim
    custom = fable_command('{"quoted": "prompt"} --model x', model="other-model", claude_bin="/opt/claude")
    assert custom[0] == "/opt/claude" and custom[custom.index("--model") + 1] == "other-model"
    assert custom[-1] == '{"quoted": "prompt"} --model x' and len(custom) == len(cmd)


# ------------------------------------------------------------------- residual gauge on the MLX reference


def test_ln_guard_policy_and_audit_layer_norm_modes() -> None:
    from ane_weights import audit_ane

    assert [ln_is_guarded(LnGuard.ALL, i) for i in (0, 1, 23)] == [True, True, True]
    assert [ln_is_guarded(LnGuard.L0_ONLY, i) for i in (0, 1, 23)] == [True, False, False]
    assert [ln_is_guarded(LnGuard.NONE, i) for i in (0, 1, 23)] == [False, False, False]
    assert LnGuard("l0") is LnGuard.L0_ONLY

    rng = np.random.default_rng(51)
    gamma = np.ones(1024, dtype=np.float32)
    beta = np.zeros(1024, dtype=np.float32)
    loud = (rng.normal(0.0, 1.0, (3, 1024)) * 40.0).astype(np.float16)  # peak far above 4: the guard rescales
    quiet = (rng.normal(0.0, 1.0, (3, 1024)) * 0.5).astype(np.float16)  # peak below 4: the guard is the identity

    def run(x: np.ndarray, guarded: bool) -> np.ndarray:
        return audit_ane._run_layer_norm_step(x, gamma, beta, "ff1", {}, audit_ane._init_category_acc(), guarded)

    assert np.array_equal(run(quiet, True), run(quiet, False))
    plain = loud.astype(np.float32)
    diff = plain - plain.mean(axis=-1, keepdims=True)
    expect = diff / np.sqrt(np.mean(diff * diff, axis=-1, keepdims=True) + np.float32(2.0**-14))
    assert np.allclose(run(loud, False).astype(np.float32), expect, atol=2e-3)
    assert np.allclose(run(loud, True).astype(np.float32), expect, atol=2e-2)  # same function up to eps and FP16


def test_residual_gauge_equivalence_and_bound_on_parakeet_mlx() -> None:
    mx = pytest.importorskip("mlx.core")
    from test_gptq import _make_synthetic_parakeet_weights

    from ane_weights.audio import compute_mel
    from ane_weights.gauges import balance_residual_stream_gauge
    from ane_weights.parakeet_ref import ParakeetMLX
    from ane_weights.transforms import measure_residual_ln_stats
    from ane_weights.types import LAYERS, MagMode

    weights = _make_synthetic_parakeet_weights(seed=61, scale=0.02)
    rng = np.random.default_rng(62)
    clip = (0.1 * rng.standard_normal(16000)).astype(np.float32)

    sums, min_var = measure_residual_ln_stats(weights, [clip])
    assert len(sums) == len(min_var) == LAYERS and all(s > 0.0 for s in sums) and all(v > 0.0 for v in min_var)
    with pytest.raises(ValueError):
        measure_residual_ln_stats(weights, [])
    # The synthetic subsampling output is almost constant per frame (variance far below the LayerNorm eps), so
    # layer 0 is exactly the regime the gauge must not touch; its stream is small and stays unscaled here.
    assert min_var[0] < 1e-5 < min(min_var[1:])
    target = 0.25 * min(sums[1:])
    assert sums[0] < target

    gauged, report = balance_residual_stream_gauge(
        weights, layer_sum_x2=sums, target_sum_x2=target, min_alpha_l0=None, layer_min_var=min_var
    )
    alphas = report.metrics["alphas"]
    assert report.metrics["recommended_ln_guard"] == "none" and alphas[0] == 1.0 and max(alphas[1:]) <= 0.5 + 1e-6
    assert max(r["eps_over_min_var_after"] for r in report.metrics["per_layer"][1:]) < 1e-3
    sums_after, _ = measure_residual_ln_stats(gauged, [clip])
    assert max(sums_after) <= target * 1.01  # every LayerNorm input now sits at or under the target
    assert np.allclose(sums_after, [r["sum_x2_after"] for r in report.metrics["per_layer"]], rtol=1e-2)

    def enc_proj(w: dict[str, np.ndarray]) -> np.ndarray:
        model = ParakeetMLX.from_weights(w, [], dtype=mx.float32)
        mel, _ = compute_mel(clip, mag_mode=MagMode.L2)
        out, _ = model.encode_all(mx.array(mel, dtype=mx.float32))
        mx.eval(out)
        return np.array(out[0], dtype=np.float32)

    base = enc_proj(weights)
    drift = float(np.max(np.abs(enc_proj(gauged) - base)))
    assert drift <= 2e-3 * float(np.max(np.abs(base)))  # invariant up to eps / (alpha^2 var)

    # The exported graph's LayerNorm (eps 2^-14, optional peak guard) on the gauged checkpoint: same function
    # up to the larger epsilon; the guard only rescales frames whose peak exceeds 4.
    assert ParakeetMLX.ln_eps == 1e-5 and ParakeetMLX.ln_guard is LnGuard.NONE
    shell = ParakeetMLX.from_weights(gauged, [], dtype=mx.float32).use_ane_layer_norm(LnGuard.L0_ONLY)
    assert shell.ln_eps == 2.0**-14 and shell.ln_guard is LnGuard.L0_ONLY
    (ref_enc,) = calibration.encode_clips(gauged, [clip])
    assert float(np.max(np.abs(ref_enc - base))) == drift
    # This synthetic layer 0 lives below both epsilons, so the larger FP16 eps visibly moves its output.
    (ane_enc,) = calibration.encode_clips(gauged, [clip], ane_ln=LnGuard.L0_ONLY)
    assert np.all(np.isfinite(ane_enc)) and float(np.max(np.abs(ane_enc - base))) > drift

    from ane_weights.parakeet_ref import _guarded_layer_norm, _layer_norm

    gamma = mx.array(rng.normal(1.0, 0.1, 1024).astype(np.float32))
    beta = mx.array(rng.normal(0.0, 0.1, 1024).astype(np.float32))
    quiet = mx.array((0.5 * rng.standard_normal((3, 1024))).astype(np.float32))
    loud = quiet * 100.0
    eps = 2.0**-14
    assert float(mx.max(mx.abs(quiet))) < 4.0
    assert np.array_equal(
        np.array(_guarded_layer_norm(quiet, gamma, beta, eps)), np.array(_layer_norm(quiet, gamma, beta, eps))
    )
    rescaled = loud / (0.25 * mx.max(mx.abs(loud), axis=-1, keepdims=True))
    assert np.allclose(
        np.array(_guarded_layer_norm(loud, gamma, beta, eps)), np.array(_layer_norm(rescaled, gamma, beta, eps)),
        atol=1e-6,
    )  # fmt: skip

    # A layer 0 measured far over the target but clamped: it stays over it and is the one layer left to guard.
    hot = [100.0 * target, *sums[1:]]
    _, rep_l0 = balance_residual_stream_gauge(weights, layer_sum_x2=hot, target_sum_x2=target, min_alpha_l0=0.9)
    assert rep_l0.metrics["alphas"][0] == 0.9 and rep_l0.metrics["alphas"][1:] == alphas[1:]
    assert rep_l0.metrics["layers_needing_ln_guard"] == [0] and rep_l0.metrics["recommended_ln_guard"] == "l0"


def test_export_ln_guard_policy_emits_guard_ops_only_where_asked() -> None:
    ct = pytest.importorskip("coremltools")
    import parakeet_coreml
    from test_gptq import _make_synthetic_parakeet_weights

    weights = _make_synthetic_parakeet_weights(seed=71, scale=0.02)
    counts: dict[LnGuard, dict[str, int]] = {}
    for guard in (LnGuard.L0_ONLY, LnGuard.NONE):
        mlmodel, _, _ = parakeet_coreml.build_encoder_model(weights, 2, ct.target.iOS17, ln_guard=guard)
        ops = [op.op_type for op in mlmodel._mil_program.functions["main"].operations]
        counts[guard] = {name: ops.count(name) for name in ("layer_norm", "reduce_max", "real_div")}
        counts[guard]["total"] = len(ops)
    assert counts[LnGuard.L0_ONLY] | {"total": 0} == {"layer_norm": 120, "reduce_max": 5, "real_div": 5, "total": 0}
    assert counts[LnGuard.NONE] | {"total": 0} == {"layer_norm": 120, "reduce_max": 0, "real_div": 0, "total": 0}
    assert counts[LnGuard.L0_ONLY]["total"] > counts[LnGuard.NONE]["total"]


def test_load_manifest_clips_windows_and_interleaving(tmp_path: Path) -> None:
    from ane_weights.audio import write_wav_f32

    clips = []
    for i in range(7):
        wav = tmp_path / f"c{i}.wav"
        write_wav_f32(wav, np.full(160, 0.01 * (i + 1), dtype=np.float32))
        clips.append({"id": f"c{i}", "wav": wav.name if i % 2 else str(wav), "text": f"t{i}"})
    manifest = tmp_path / "manifest.json"
    manifest.write_text(json.dumps({"clips": clips}), encoding="utf-8")

    def ids(**kw: int) -> list[str]:
        return [c["id"] for c in calibration.load_manifest_clips(manifest, **kw)]

    assert ids() == [f"c{i}" for i in range(7)]
    assert ids(start=2, count=3) == ["c2", "c3", "c4"] and ids(start=5, count=9) == ["c5", "c6"]
    fit, val = ids(start=1, count=3, step=2), ids(start=2, count=3, step=2)
    assert fit == ["c1", "c3", "c5"] and val == ["c2", "c4", "c6"] and not set(fit) & set(val)
    first = calibration.load_manifest_clips(manifest, count=1)[0]
    assert first["text"] == "t0" and first["audio"].dtype == np.float32 and abs(float(first["audio"][0]) - 0.01) < 1e-3
    for bad in (dict(start=-1), dict(count=0), dict(step=0)):
        with pytest.raises(ValueError):
            calibration.load_manifest_clips(manifest, **bad)
    assert len(calibration.load_nonspeech_clips(manifest)) == 7
    assert len(calibration.load_nonspeech_clips(None)) >= 3


def test_new_modules_export_their_public_surface() -> None:
    for mod in (calibration, cma_es, raw_weights):
        exported = mod.__all__
        assert sorted(set(exported)) == sorted(exported), mod.__name__
        assert all(hasattr(mod, name) for name in exported), mod.__name__
        defined = {
            name
            for name, obj in vars(mod).items()
            if not name.startswith("_") and getattr(obj, "__module__", None) == mod.__name__
        }
        assert defined <= set(exported), (mod.__name__, sorted(defined - set(exported)))
