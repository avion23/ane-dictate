"""Calibration scoring of the TDT decoder head on cached encoder outputs.

The encoder is the expensive part of a transcription and the head the cheap one, so everything that only
edits the head (raw-weights patches, CMA-ES head refinement) scores candidates against `enc_proj` matrices
computed once. `decode_rows` runs the greedy TDT loop of `ParakeetMLX.decode_greedy` for many
(clip, head variant) rows at once: every loop iteration is one GEMM over all rows still decoding.
"""

from __future__ import annotations

import difflib
import json
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from ane_weights.asr_metrics import edit_ops, normalize_asr_words
from ane_weights.policy import LnGuard
from ane_weights.safetensors_io import detokenize_words, join_words
from ane_weights.types import BLANK_ID, DURATIONS, JOINT_DIM, MAX_SYMBOLS, OUTPUTS, PRED_DIM, VOCAB

PUNCTUATION_MARKS: tuple[str, ...] = (".", ",", "?")
# Loss weight of one punctuation-count mismatch relative to one word error.
PUNCT_ERROR_WEIGHT: float = 0.5
# Extra selection cost of a deleted word over a substituted or inserted one (1.25 vs 1.0): a head that goes
# quiet (inflated <blank>, dropped number tokens) must not tie with one that mishears.
DELETION_EXTRA_WEIGHT: float = 0.25


@dataclass(frozen=True)
class TdtHead:
    """FP32 NumPy tensors of the CPU decoder head (prediction LSTM, joint.pred, joint output layer)."""

    embed: np.ndarray  # [VOCAB + 1, PRED_DIM]
    lstm_wx: tuple[np.ndarray, np.ndarray]  # each [4 * PRED_DIM, PRED_DIM]
    lstm_wh: tuple[np.ndarray, np.ndarray]
    lstm_b: tuple[np.ndarray, np.ndarray]
    pred_w: np.ndarray  # [JOINT_DIM, PRED_DIM]
    pred_b: np.ndarray  # [JOINT_DIM]
    out_w: np.ndarray  # [OUTPUTS, JOINT_DIM]
    out_b: np.ndarray  # [OUTPUTS]

    @classmethod
    def from_weights(cls, weights: dict[str, Any]) -> TdtHead:
        """Builds the head from a checkpoint weight map (NumPy or MLX arrays)."""

        def f32(key: str) -> np.ndarray:
            return np.ascontiguousarray(np.array(weights[key], dtype=np.float32))

        head = cls(
            embed=f32("decoder.prediction.embed.weight"),
            lstm_wx=(f32("decoder.prediction.dec_rnn.lstm.0.Wx"), f32("decoder.prediction.dec_rnn.lstm.1.Wx")),
            lstm_wh=(f32("decoder.prediction.dec_rnn.lstm.0.Wh"), f32("decoder.prediction.dec_rnn.lstm.1.Wh")),
            lstm_b=(f32("decoder.prediction.dec_rnn.lstm.0.bias"), f32("decoder.prediction.dec_rnn.lstm.1.bias")),
            pred_w=f32("joint.pred.weight"),
            pred_b=f32("joint.pred.bias"),
            out_w=f32("joint.joint_net.2.weight"),
            out_b=f32("joint.joint_net.2.bias"),
        )
        if head.out_w.shape != (OUTPUTS, JOINT_DIM) or head.out_b.shape != (OUTPUTS,):
            raise ValueError(f"joint output layer has shape {head.out_w.shape} / {head.out_b.shape}")
        if head.pred_w.shape != (JOINT_DIM, PRED_DIM) or head.embed.shape[1] != PRED_DIM:
            raise ValueError(f"prediction network has shape {head.pred_w.shape} / {head.embed.shape}")
        return head


@dataclass(frozen=True)
class DecodedRow:
    """Greedy TDT decode of one row: emitted tokens and the loop statistics the telemetry is built from."""

    token_ids: tuple[int, ...]
    end_frames: tuple[int, ...]
    steps: int  # joint evaluations
    blank_steps: int  # of which chose <blank>
    duration_hist: tuple[int, ...]  # chosen duration bin per joint evaluation, len(DURATIONS)
    forced_advances: int  # MAX_SYMBOLS guard firings


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -50.0, 50.0)))


def _lstm_rows(
    head: TdtHead, inp: np.ndarray, h: np.ndarray, c: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """One step of the 2-layer prediction LSTM for N rows: inp [N, P], h/c [N, 2, P] -> (top h, h', c')."""
    x = inp
    h_new = np.empty_like(h)
    c_new = np.empty_like(c)
    p = PRED_DIM
    for layer in range(2):
        gates = x @ head.lstm_wx[layer].T + h[:, layer] @ head.lstm_wh[layer].T + head.lstm_b[layer]
        i_g = _sigmoid(gates[:, 0:p])
        f_g = _sigmoid(gates[:, p : 2 * p])
        g_g = np.tanh(gates[:, 2 * p : 3 * p])
        o_g = _sigmoid(gates[:, 3 * p : 4 * p])
        c_l = f_g * c[:, layer] + i_g * g_g
        h_l = o_g * np.tanh(c_l)
        c_new[:, layer] = c_l
        h_new[:, layer] = h_l
        x = h_l
    return x, h_new, c_new


def decode_rows(
    head: TdtHead,
    enc: Sequence[np.ndarray],
    row_clip: np.ndarray,
    *,
    enc_scale: np.ndarray | None = None,
    pred_scale: np.ndarray | None = None,
    out_bias: np.ndarray | None = None,
) -> list[DecodedRow]:
    """Greedy TDT decode of R rows; row r decodes clip `row_clip[r]` under its own head variant.

    Row r evaluates logits = out_w @ relu(enc_scale[r] * enc_t + pred_scale[r] * pred) + out_bias[r], i.e. the
    head with joint.enc.{weight,bias} scaled by enc_scale[r], joint.pred.{weight,bias} by pred_scale[r] and
    joint_net.2.bias replaced by out_bias[r]. Defaults are the unmodified head. The control flow per row is
    the one of `ParakeetMLX.decode_greedy` / src/asr/parakeet/common.cpp.

    Time O(sum over rows of (T_r + tokens_r) * OUTPUTS * JOINT_DIM), all of it inside BLAS; memory
    O(R * OUTPUTS) for the logits of one iteration.
    """
    rows = np.asarray(row_clip, dtype=np.int64).reshape(-1)
    n_rows = rows.size
    if n_rows == 0:
        return []
    if rows.min() < 0 or rows.max() >= len(enc):
        raise ValueError(f"row_clip refers to clips outside [0, {len(enc)})")
    lens = np.array([e.shape[0] for e in enc], dtype=np.int64)
    enc_pad = np.zeros((len(enc), max(int(lens.max()), 1), JOINT_DIM), dtype=np.float32)
    for k, e in enumerate(enc):
        if e.ndim != 2 or e.shape[1] != JOINT_DIM:
            raise ValueError(f"enc[{k}] must be [T, {JOINT_DIM}], got {e.shape}")
        enc_pad[k, : e.shape[0]] = e

    def per_row(arr: np.ndarray | None, name: str) -> np.ndarray:
        if arr is None:
            return np.ones(n_rows, dtype=np.float32)
        out = np.asarray(arr, dtype=np.float32).reshape(-1)
        if out.shape != (n_rows,) or not np.all(np.isfinite(out)):
            raise ValueError(f"{name} must hold {n_rows} finite values")
        return out

    s_enc = per_row(enc_scale, "enc_scale")
    s_pred = per_row(pred_scale, "pred_scale")
    if out_bias is None:
        bias = np.broadcast_to(head.out_b, (n_rows, OUTPUTS))
    else:
        bias = np.asarray(out_bias, dtype=np.float32)
        if bias.shape != (n_rows, OUTPUTS) or not np.all(np.isfinite(bias)):
            raise ValueError(f"out_bias must be finite [{n_rows}, {OUTPUTS}], got {bias.shape}")

    row_len = lens[rows]
    step = np.zeros(n_rows, dtype=np.int64)
    symbols = np.zeros(n_rows, dtype=np.int64)
    h = np.zeros((n_rows, 2, PRED_DIM), dtype=np.float32)
    c = np.zeros((n_rows, 2, PRED_DIM), dtype=np.float32)
    top, h, c = _lstm_rows(head, np.zeros((n_rows, PRED_DIM), dtype=np.float32), h, c)
    pred = (top @ head.pred_w.T + head.pred_b) * s_pred[:, None]

    tok_ids: list[list[int]] = [[] for _ in range(n_rows)]
    end_frames: list[list[int]] = [[] for _ in range(n_rows)]
    steps = np.zeros(n_rows, dtype=np.int64)
    blanks = np.zeros(n_rows, dtype=np.int64)
    dur_hist = np.zeros((n_rows, len(DURATIONS)), dtype=np.int64)
    forced = np.zeros(n_rows, dtype=np.int64)
    durations = np.asarray(DURATIONS, dtype=np.int64)

    active = np.flatnonzero(step < row_len)
    while active.size:
        frames = enc_pad[rows[active], step[active]]
        hidden = np.maximum(frames * s_enc[active, None] + pred[active], 0.0)
        logits = hidden @ head.out_w.T + bias[active]
        tok = np.argmax(logits[:, : VOCAB + 1], axis=1)
        dur_idx = np.argmax(logits[:, VOCAB + 1 :], axis=1)
        skip = durations[dur_idx]
        is_blank = tok == BLANK_ID

        steps[active] += 1
        blanks[active] += is_blank
        np.add.at(dur_hist, (active, dur_idx), 1)

        emit = np.flatnonzero(~is_blank)
        if emit.size:
            emit_rows = active[emit]
            ends = np.minimum(step[emit_rows] + np.maximum(skip[emit], 1), row_len[emit_rows])
            for r, t_id, end in zip(emit_rows.tolist(), tok[emit].tolist(), ends.tolist(), strict=True):
                tok_ids[r].append(t_id)
                end_frames[r].append(end)
            top, h_e, c_e = _lstm_rows(head, head.embed[tok[emit]], h[emit_rows], c[emit_rows])
            h[emit_rows] = h_e
            c[emit_rows] = c_e
            pred[emit_rows] = (top @ head.pred_w.T + head.pred_b) * s_pred[emit_rows, None]

        advance = np.where(is_blank & (skip == 0), 1, skip)
        stalled = advance == 0
        symbols[active] = np.where(stalled, symbols[active] + 1, 0)
        over = stalled & (symbols[active] >= MAX_SYMBOLS)
        advance = advance + over
        forced[active] += over
        symbols[active[over]] = 0
        step[active] += advance
        active = active[step[active] < row_len[active]]

    return [
        DecodedRow(
            token_ids=tuple(tok_ids[r]),
            end_frames=tuple(end_frames[r]),
            steps=int(steps[r]),
            blank_steps=int(blanks[r]),
            duration_hist=tuple(int(v) for v in dur_hist[r]),
            forced_advances=int(forced[r]),
        )
        for r in range(n_rows)
    ]


def tokens_to_text(pieces: list[str], row: DecodedRow) -> str:
    """Detokenizes a decoded row exactly like `ParakeetMLX.transcribe`."""
    tokens = [
        {"id": t, "end_frame": e, "prob": 1.0} for t, e in zip(row.token_ids, row.end_frames, strict=True)
    ]
    return join_words(detokenize_words(pieces, tokens))


@dataclass(frozen=True)
class CalibrationSet:
    """Cached encoder outputs of labelled speech clips and of non-speech clips that must decode to nothing."""

    speech_enc: tuple[np.ndarray, ...]  # each [T, JOINT_DIM]
    speech_refs: tuple[str, ...]
    nonspeech_enc: tuple[np.ndarray, ...]
    speech_languages: tuple[str, ...] | None = None

    def __post_init__(self) -> None:
        if len(self.speech_enc) != len(self.speech_refs):
            raise ValueError(f"{len(self.speech_enc)} speech clips but {len(self.speech_refs)} references")
        if not self.speech_enc:
            raise ValueError("CalibrationSet needs at least one speech clip")
        if self.speech_languages is not None and len(self.speech_languages) != len(self.speech_refs):
            raise ValueError(
                f"{len(self.speech_refs)} speech references but {len(self.speech_languages)} languages"
            )

    @property
    def enc(self) -> tuple[np.ndarray, ...]:
        """Speech clips first, then non-speech clips: the clip index space of `decode_rows`."""
        return self.speech_enc + self.nonspeech_enc


@dataclass(frozen=True)
class CalibScore:
    """Counts behind one calibration loss; integers so that equal transcripts give equal scores exactly.

    Word counts are taken on `asr_metrics.normalize_asr_words` of reference and hypothesis (numbers, titles,
    contractions and spellings folded), so `word_errors` / `ref_words` are the normalized word errors; the
    `norm_*` properties name that explicitly, in the vocabulary of `asr_metrics.summarize`.
    """

    clips: int
    exact_clips: int
    ref_words: int
    substitutions: int
    deletions: int
    insertions: int
    punct_ref: int
    punct_hyp: int
    punct_abs_diff: int
    nonspeech_clips: int
    nonspeech_tokens: int

    @property
    def word_errors(self) -> int:
        return self.substitutions + self.deletions + self.insertions

    @property
    def norm_word_errors(self) -> int:
        return self.word_errors

    @property
    def norm_ref_words(self) -> int:
        return self.ref_words

    @property
    def norm_wer_pct(self) -> float:
        """Normalized word error rate in percent (unrounded)."""
        return 100.0 * self.norm_word_errors / max(self.norm_ref_words, 1)

    @property
    def deletion_rate_pct(self) -> float:
        """Deleted reference words in percent: the axis a blank-biased head games (`pipeline.StageFitness`)."""
        return 100.0 * self.deletions / max(self.ref_words, 1)

    @property
    def one_word_quantum_pct(self) -> float | None:
        """The WER step one word makes on this set, 100 / reference words; None without reference words."""
        return 100.0 / self.ref_words if self.ref_words else None

    @property
    def loss(self) -> float:
        """(word errors + PUNCT_ERROR_WEIGHT * punctuation-count mismatches) per reference word."""
        return (self.word_errors + PUNCT_ERROR_WEIGHT * self.punct_abs_diff) / max(self.ref_words, 1)

    @property
    def selection_loss(self) -> float:
        """`loss` + DELETION_EXTRA_WEIGHT * deletions per reference word: what candidates are ranked by.

        >= `loss`, equal to it without deletions, and non-decreasing in each of substitutions, deletions,
        insertions and punctuation mismatches. The numerator is a multiple of 1/4, hence exact in binary FP,
        so two scores of one clip set compare exactly as their counts do.
        """
        weighted = self.word_errors + DELETION_EXTRA_WEIGHT * self.deletions + PUNCT_ERROR_WEIGHT * self.punct_abs_diff
        return weighted / max(self.ref_words, 1)

    def to_dict(self) -> dict[str, Any]:
        return {
            "clips": self.clips,
            "exact_clips": self.exact_clips,
            "ref_words": self.ref_words,
            "substitutions": self.substitutions,
            "deletions": self.deletions,
            "insertions": self.insertions,
            "word_errors": self.word_errors,
            "wer_pct": round(100.0 * self.word_errors / max(self.ref_words, 1), 3),
            "norm_word_errors": self.norm_word_errors,
            "norm_ref_words": self.norm_ref_words,
            "norm_wer_pct": round(self.norm_wer_pct, 3),
            "deletion_rate_pct": round(self.deletion_rate_pct, 3),
            "one_word_quantum_pct": self.one_word_quantum_pct,
            "punct_ref": self.punct_ref,
            "punct_hyp": self.punct_hyp,
            "punct_abs_diff": self.punct_abs_diff,
            "nonspeech_clips": self.nonspeech_clips,
            "nonspeech_tokens": self.nonspeech_tokens,
            "loss": self.loss,
            "selection_loss": self.selection_loss,
        }


def strictly_better(after: CalibScore, before: CalibScore) -> bool:
    """The commit rule of every head edit: a strict Pareto improvement on (non-speech tokens, selection loss).

    Neither quantity may get worse and at least one must get better. From a checkpoint that is silent on the
    non-speech clips this is exactly "strictly lower loss and still not a single non-speech token"; from one
    that already emits some, it admits repairs and speech gains but never one paid for with the other. The
    loss is `CalibScore.selection_loss`, so trading a substitution for a deletion is a regression.
    """
    if after.nonspeech_tokens > before.nonspeech_tokens or after.selection_loss > before.selection_loss:
        return False
    return after.nonspeech_tokens < before.nonspeech_tokens or after.selection_loss < before.selection_loss


def _punct_counts(text: str) -> Counter[str]:
    return Counter(ch for ch in text if ch in PUNCTUATION_MARKS)


def score_transcripts(
    refs: Sequence[str],
    hyps: Sequence[str],
    nonspeech_token_counts: Sequence[int],
    *,
    languages: Sequence[str] | None = None,
) -> CalibScore:
    """Scores hypotheses against references with the ASR word normalization of `asr_metrics`.

    `languages` gives the language of each reference (English when omitted): a non-English clip is compared in
    its own orthography, without the English title, contraction, spelling and number rules.
    """
    if len(refs) != len(hyps):
        raise ValueError(f"{len(refs)} references but {len(hyps)} hypotheses")
    langs = ["en"] * len(refs) if languages is None else list(languages)
    if len(langs) != len(refs):
        raise ValueError(f"{len(refs)} references but {len(langs)} languages")
    subs = dels = ins = ref_words = exact = punct_ref = punct_hyp = punct_diff = 0
    for ref, hyp, language in zip(refs, hyps, langs, strict=True):
        ref_w = normalize_asr_words(ref, language=language)
        hyp_w = normalize_asr_words(hyp, language=language)
        s, d, i = edit_ops(ref_w, hyp_w)
        subs += s
        dels += d
        ins += i
        ref_words += len(ref_w)
        exact += int(s + d + i == 0)
        pr = _punct_counts(ref)
        ph = _punct_counts(hyp)
        punct_ref += sum(pr.values())
        punct_hyp += sum(ph.values())
        punct_diff += sum(abs(pr[m] - ph[m]) for m in PUNCTUATION_MARKS)
    return CalibScore(
        clips=len(refs),
        exact_clips=exact,
        ref_words=ref_words,
        substitutions=subs,
        deletions=dels,
        insertions=ins,
        punct_ref=punct_ref,
        punct_hyp=punct_hyp,
        punct_abs_diff=punct_diff,
        nonspeech_clips=len(nonspeech_token_counts),
        nonspeech_tokens=int(sum(nonspeech_token_counts)),
    )


def score_head_variants(
    head: TdtHead,
    pieces: list[str],
    calib: CalibrationSet,
    *,
    enc_scale: np.ndarray | None = None,
    pred_scale: np.ndarray | None = None,
    out_bias: np.ndarray | None = None,
) -> list[CalibScore]:
    """Scores V head variants (see `decode_rows`; all None is the one unmodified head) on the whole set."""
    n_var = 1
    for arr in (enc_scale, pred_scale, out_bias):
        if arr is not None:
            n_var = int(np.asarray(arr).shape[0])
            break
    enc = calib.enc
    n_clips = len(enc)
    n_speech = len(calib.speech_enc)
    row_clip = np.tile(np.arange(n_clips), n_var)

    def expand(arr: np.ndarray | None) -> np.ndarray | None:
        return None if arr is None else np.repeat(np.asarray(arr, dtype=np.float32), n_clips, axis=0)

    decoded = decode_rows(
        head, enc, row_clip, enc_scale=expand(enc_scale), pred_scale=expand(pred_scale), out_bias=expand(out_bias)
    )
    scores: list[CalibScore] = []
    for v in range(n_var):
        rows = decoded[v * n_clips : (v + 1) * n_clips]
        hyps = [tokens_to_text(pieces, row) for row in rows[:n_speech]]
        scores.append(
            score_transcripts(
                calib.speech_refs,
                hyps,
                [len(row.token_ids) for row in rows[n_speech:]],
                languages=calib.speech_languages,
            )
        )
    return scores


def score_head(head: TdtHead, pieces: list[str], calib: CalibrationSet) -> CalibScore:
    """Calibration score of one head."""
    return score_head_variants(head, pieces, calib)[0]


def calibration_telemetry(
    head: TdtHead, pieces: list[str], calib: CalibrationSet, *, top_confusions: int = 12
) -> dict[str, Any]:
    """Compact decode statistics for an LLM prompt: error split, blank/duration behaviour, confusion pairs."""
    enc = calib.enc
    n_speech = len(calib.speech_enc)
    decoded = decode_rows(head, enc, np.arange(len(enc)))
    speech_rows = decoded[:n_speech]
    hyps = [tokens_to_text(pieces, row) for row in speech_rows]
    score = score_transcripts(
        calib.speech_refs,
        hyps,
        [len(row.token_ids) for row in decoded[n_speech:]],
        languages=calib.speech_languages,
    )

    steps = sum(row.steps for row in speech_rows)
    frames = sum(int(e.shape[0]) for e in calib.speech_enc)
    dur_hist = np.sum([row.duration_hist for row in speech_rows], axis=0)
    confusions: Counter[tuple[str, str]] = Counter()
    punct_ref: Counter[str] = Counter()
    punct_hyp: Counter[str] = Counter()
    langs = calib.speech_languages if calib.speech_languages is not None else ("en",) * len(calib.speech_refs)
    for ref, hyp, language in zip(calib.speech_refs, hyps, langs, strict=True):
        punct_ref.update(_punct_counts(ref))
        punct_hyp.update(_punct_counts(hyp))
        ref_w = normalize_asr_words(ref, language=language)
        hyp_w = normalize_asr_words(hyp, language=language)
        for tag, i1, i2, j1, j2 in difflib.SequenceMatcher(a=ref_w, b=hyp_w, autojunk=False).get_opcodes():
            if tag != "equal":
                confusions[(" ".join(ref_w[i1:i2]), " ".join(hyp_w[j1:j2]))] += 1
    return {
        "score": score.to_dict(),
        "frames": frames,
        "joint_steps": steps,
        "blank_step_rate": round(sum(row.blank_steps for row in speech_rows) / max(steps, 1), 4),
        "tokens_per_frame": round(sum(len(row.token_ids) for row in speech_rows) / max(frames, 1), 4),
        "skip_gt1_rate": round(float(dur_hist[2:].sum()) / max(steps, 1), 4),
        "duration_hist": {str(d): int(n) for d, n in zip(DURATIONS, dur_hist, strict=True)},
        "forced_advances": sum(row.forced_advances for row in speech_rows),
        "punctuation_ref": {m: punct_ref[m] for m in PUNCTUATION_MARKS},
        "punctuation_hyp": {m: punct_hyp[m] for m in PUNCTUATION_MARKS},
        "confusions_ref_to_hyp": [
            {"ref": r, "hyp": h, "count": n} for (r, h), n in confusions.most_common(top_confusions)
        ],
    }


def encode_clips(
    weights: dict[str, np.ndarray],
    clips: Sequence[np.ndarray],
    *,
    ane_ln: LnGuard | None = None,
) -> tuple[np.ndarray, ...]:
    """MLX encoder outputs enc_proj [T, JOINT_DIM] for 16 kHz mono clips.

    `ane_ln=None` is the FP32 reference LayerNorm; a guard policy selects the exported graph's LayerNorm
    (`ParakeetMLX.use_ane_layer_norm`), which is what a residual-gauged checkpoint is deployed with.
    """
    import mlx.core as mx

    from ane_weights.audio import compute_mel
    from ane_weights.parakeet_ref import ParakeetMLX
    from ane_weights.types import MagMode

    model = ParakeetMLX.from_weights(weights, [], dtype=mx.float32)
    if ane_ln is not None:
        model.use_ane_layer_norm(ane_ln)
    out: list[np.ndarray] = []
    for clip in clips:
        mel_np, _ = compute_mel(clip, mag_mode=MagMode.L2)
        enc_proj, _ = model.encode_all(mx.array(mel_np, dtype=mx.float32))
        mx.eval(enc_proj)
        enc_np = np.array(enc_proj[0], dtype=np.float32)
        if not np.all(np.isfinite(enc_np)):
            raise FloatingPointError("encoder produced non-finite enc_proj on a calibration clip")
        out.append(enc_np)
    return tuple(out)


def default_nonspeech_clips(seed: int = 7) -> list[np.ndarray]:
    """Digital silence, faint white noise and the HVAC pink-noise items of the acoustic trigger bank."""
    from ane_weights.audio import build_acoustic_trigger_bank
    from ane_weights.types import RATE

    rng = np.random.default_rng(seed)
    clips = [
        np.zeros(2 * RATE, dtype=np.float32),
        (10.0 ** (-60.0 / 20.0) * rng.standard_normal(2 * RATE)).astype(np.float32),
    ]
    clips.extend(
        np.asarray(item["audio"], dtype=np.float32)
        for item in build_acoustic_trigger_bank(seed=42)
        if item["category"] == "hvac_pink"
    )
    return clips


def load_nonspeech_clips(manifest_path: str | Path | None) -> list[np.ndarray]:
    """Audio of every clip in a non-speech manifest, or `default_nonspeech_clips()` when no manifest is given."""
    if manifest_path is None:
        return default_nonspeech_clips()
    return [item["audio"] for item in load_manifest_clips(manifest_path)]


def resolve_manifest_wav(manifest_dir: Path, wav: str | Path) -> Path:
    """Path of a manifest's WAV entry: relative entries are relative to the manifest.

    A manifest copied into the cache keeps the absolute paths of the directory it was generated in. When such a
    path no longer exists, the file of the same name next to the manifest, or in its `clips/` directory, is the
    clip; an entry found in none of these places is returned as written, so reading it names the missing file.
    """
    given = Path(wav)
    if not given.is_absolute():
        return manifest_dir / given
    if given.is_file():
        return given
    for candidate in (manifest_dir / given.name, manifest_dir / "clips" / given.name):
        if candidate.is_file():
            return candidate
    return given


def load_manifest_clips(
    manifest_path: str | Path, *, start: int = 0, count: int | None = None, step: int = 1
) -> list[dict[str, Any]]:
    """`count` entries start, start + step, ... of a `{"clips": [{"wav", "text", ...}]}` manifest, audio loaded.

    step = 2 with start and start + 1 gives two interleaved, disjoint sets that share the manifest's ordering
    (prompt groups, voices), which contiguous windows of a grouped manifest do not.
    """
    from ane_weights.gptq import read_audio_16k_f32

    path = Path(manifest_path)
    entries = json.loads(path.read_text(encoding="utf-8"))["clips"]
    if start < 0 or step < 1 or (count is not None and count < 1):
        raise ValueError(f"invalid manifest window start={start} count={count} step={step}")
    window = entries[start::step][:count]
    out: list[dict[str, Any]] = []
    for entry in window:
        wav = resolve_manifest_wav(path.parent, entry["wav"])
        item: dict[str, Any] = {"id": entry["id"], "text": entry["text"], "audio": read_audio_16k_f32(wav)}
        lang = entry.get("language") or entry.get("lang")
        if lang is not None:
            item["language"] = str(lang)
        out.append(item)
    return out


def build_calibration_set(
    weights: dict[str, np.ndarray],
    speech: Sequence[dict[str, Any]],
    nonspeech: Sequence[np.ndarray],
    *,
    ane_ln: LnGuard | None = None,
) -> CalibrationSet:
    """Encodes labelled speech (`load_manifest_clips` entries) and non-speech audio with `weights`' encoder."""
    enc = encode_clips(weights, [item["audio"] for item in speech] + list(nonspeech), ane_ln=ane_ln)
    n_speech = len(speech)
    speech_languages = (
        tuple(str(item.get("language", "en")) for item in speech)
        if any("language" in item for item in speech)
        else None
    )
    return CalibrationSet(
        speech_enc=enc[:n_speech],
        speech_refs=tuple(item["text"] for item in speech),
        nonspeech_enc=enc[n_speech:],
        speech_languages=speech_languages,
    )


__all__ = [
    "DELETION_EXTRA_WEIGHT",
    "PUNCTUATION_MARKS",
    "PUNCT_ERROR_WEIGHT",
    "CalibScore",
    "CalibrationSet",
    "DecodedRow",
    "TdtHead",
    "build_calibration_set",
    "calibration_telemetry",
    "decode_rows",
    "default_nonspeech_clips",
    "encode_clips",
    "load_manifest_clips",
    "load_nonspeech_clips",
    "resolve_manifest_wav",
    "score_head",
    "score_head_variants",
    "score_transcripts",
    "strictly_better",
    "tokens_to_text",
]
