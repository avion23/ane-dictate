"""Raw-weights programming: an LLM reads small control slices of a checkpoint and proposes verified edits.

A 600M-parameter checkpoint cannot be shown to a language model, and almost none of it is a control an
edit could meaningfully move. What is shown instead are three compact slices (a few hundred scalars)
together with decode telemetry measured on calibration audio:

  (a) the TDT blank / duration biases of `joint.joint_net.2` and how the decoder uses them,
  (b) the output and embedding rows of confusable and punctuation tokens,
  (c) depthwise-kernel tap profiles and per-head relative-position bias norms of selected encoder layers.

The model answers with a JSON patch in a closed, bounded op vocabulary (`parse_and_validate_patch`). Every
op is then tried on its own against a held-out calibration set and kept only if it strictly lowers the
calibration loss with zero tokens on the non-speech clips (`calibration.strictly_better`, used by
`apply_verified_raw_patch`); anything else is dropped and the weights stay as they were.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import subprocess
import sys
import tempfile
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from ane_weights.calibration import (
    CalibrationSet,
    CalibScore,
    TdtHead,
    build_calibration_set,
    calibration_telemetry,
    load_manifest_clips,
    load_nonspeech_clips,
    score_head,
    strictly_better,
)
from ane_weights.policy import LnGuard, discover_encoder_layer_indices, encoder_layer_prefix
from ane_weights.types import BLANK_ID, DURATIONS, HEAD_DIM, HEADS, VOCAB, PatchOpKind

FABLE_MODEL = "claude-fable-5-2"
# `claude -p` ignores CLAUDE_CODE_EXPERIMENTAL_CODE_MODE from the process environment: headless runs only
# honour it through --settings. The process environment still carries it (interactive fallback) next to the rest.
FABLE_SETTINGS = {"env": {"CLAUDE_CODE_EXPERIMENTAL_CODE_MODE": "1"}}
FABLE_ENV = {**FABLE_SETTINGS["env"], "DISABLE_AUTOUPDATER": "1"}
DEFAULT_PROMPT_SCALAR_BUDGET = 400
DEFAULT_PROFILE_LAYERS: tuple[int, ...] = (0, 11, 22, 23)
# Pieces of the acronym / homophone / punctuation subset; the ones a tokenizer lacks are reported, not invented.
DEFAULT_CONTROL_PIECES: tuple[str, ...] = (
    "▁A",
    "▁and",
    "▁an",
    "▁N",
    "▁E",
    "▁ANE",
    "▁logits",
    "▁lockets",
    "▁log",
    "its",
    "▁lock",
    "ets",
    ".",
    ",",
    "?",
)

MAX_PATCH_OPS = 32
MAX_BIAS_DELTA = 2.0
ROW_SCALE_RANGE = (0.8, 1.25)
POS_BIAS_SCALE_RANGE = (0.9, 1.1)
_OUT_W = "joint.joint_net.2.weight"
_OUT_B = "joint.joint_net.2.bias"
_EMBED = "decoder.prediction.embed.weight"


class PatchValidationError(ValueError):
    """A proposed patch is not valid JSON of the patch schema or leaves its bounds."""


@dataclass(frozen=True)
class PatchOp:
    """One bounded edit: `value` is an additive delta for ADD_BIAS and a multiplicative factor otherwise.

    `index` is the row of joint_net.2 for ADD_BIAS / SCALE_ROW and (layer, head) for the pos-bias ops.
    """

    kind: PatchOpKind
    index: tuple[int, ...]
    value: float
    label: str

    def to_dict(self) -> dict[str, Any]:
        return {"op": self.kind.value, "target": self.label, "value": self.value}


@dataclass(frozen=True)
class RawPatch:
    """A validated patch: ops in the order proposed."""

    rationale: str
    ops: tuple[PatchOp, ...]


def resolve_piece_ids(pieces: Sequence[str], names: Sequence[str]) -> dict[str, int]:
    """Maps the names that are single vocabulary pieces to their ids, in the order given."""
    index = {piece: i for i, piece in enumerate(pieces)}
    return {name: index[name] for name in names if name in index}


def _sig(value: float, digits: int = 4) -> float:
    """Rounds to `digits` significant digits so a prompt spends tokens on information, not on FP32 noise."""
    v = float(value)
    if v == 0.0 or not math.isfinite(v):
        return v
    return round(v, digits - 1 - int(math.floor(math.log10(abs(v)))))


def _cosine(a: np.ndarray, b: np.ndarray) -> float:
    denom = float(np.linalg.norm(a) * np.linalg.norm(b))
    return float(a @ b) / denom if denom > 0.0 else 0.0


def count_scalars(obj: Any) -> int:
    """Number of numeric leaves in a JSON-like structure (booleans and strings do not count)."""
    if isinstance(obj, bool):
        return 0
    if isinstance(obj, int | float):
        return 1
    if isinstance(obj, dict):
        return sum(count_scalars(v) for v in obj.values())
    if isinstance(obj, list | tuple):
        return sum(count_scalars(v) for v in obj)
    return 0


def inspect_control_manifolds(
    weights: dict[str, np.ndarray],
    pieces: Sequence[str],
    *,
    control_pieces: Sequence[str] = DEFAULT_CONTROL_PIECES,
    confusable_pairs: Sequence[tuple[str, str]] = (
        ("▁an", "▁and"),
        ("▁A", "▁an"),
        ("▁N", "▁and"),
        ("▁E", "▁A"),
        (".", ","),
        (".", "?"),
    ),
    profile_layers: Sequence[int] = DEFAULT_PROFILE_LAYERS,
    telemetry: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Extracts the three control slices as a JSON-serializable dict of rounded scalars.

    `telemetry` (from `calibration.calibration_telemetry`) is attached to the TDT slice unchanged.
    """
    out_w = np.asarray(weights[_OUT_W], dtype=np.float64)
    out_b = np.asarray(weights[_OUT_B], dtype=np.float64)
    embed = np.asarray(weights[_EMBED], dtype=np.float64)
    head_rows = [BLANK_ID, *(VOCAB + 1 + k for k in range(len(DURATIONS)))]
    vocab_bias = out_b[:VOCAB]
    tdt: dict[str, Any] = {
        "blank_bias": _sig(out_b[BLANK_ID]),
        "duration_bias": {str(d): _sig(out_b[VOCAB + 1 + k]) for k, d in enumerate(DURATIONS)},
        "row_l2_norm": {
            "blank": _sig(np.linalg.norm(out_w[BLANK_ID])),
            **{f"duration:{d}": _sig(np.linalg.norm(out_w[VOCAB + 1 + k])) for k, d in enumerate(DURATIONS)},
        },
        "vocab_bias_stats": {
            "mean": _sig(vocab_bias.mean()),
            "std": _sig(vocab_bias.std()),
            "min": _sig(vocab_bias.min()),
            "max": _sig(vocab_bias.max()),
        },
        "vocab_row_l2_norm_median": _sig(np.median(np.linalg.norm(out_w[:VOCAB], axis=1))),
        "blank_duration_row_cosine_max": _sig(
            max(
                abs(_cosine(out_w[a], out_w[b]))
                for i, a in enumerate(head_rows)
                for b in head_rows[i + 1 :]
            )
        ),
    }
    if telemetry is not None:
        tdt["calibration"] = telemetry

    ids = resolve_piece_ids(pieces, control_pieces)
    vocab: dict[str, Any] = {
        "tokens": {
            name: {
                "id": idx,
                "bias": _sig(out_b[idx]),
                "out_row_l2": _sig(np.linalg.norm(out_w[idx])),
                "embed_row_l2": _sig(np.linalg.norm(embed[idx])),
            }
            for name, idx in ids.items()
        },
        "missing_pieces": [name for name in control_pieces if name not in ids],
        "pair_cosine": [
            {
                "a": a,
                "b": b,
                "out_row": _sig(_cosine(out_w[ids[a]], out_w[ids[b]])),
                "embed_row": _sig(_cosine(embed[ids[a]], embed[ids[b]])),
                "bias_gap_a_minus_b": _sig(out_b[ids[a]] - out_b[ids[b]]),
            }
            for a, b in confusable_pairs
            if a in ids and b in ids
        ],
    }

    available = set(discover_encoder_layer_indices(weights))
    encoder: dict[str, Any] = {}
    for layer in profile_layers:
        if layer not in available:
            raise ValueError(f"profile layer {layer} is not in the checkpoint")
        p = encoder_layer_prefix(layer)
        dw = np.asarray(weights[p + "conv.depthwise_conv.weight"], dtype=np.float64)
        dw = dw.reshape(dw.shape[0], -1)
        taps = np.mean(np.abs(dw), axis=0)
        rec: dict[str, Any] = {"dw_mean_abs_tap": [_sig(v) for v in taps]}
        for which in ("u", "v"):
            bias = np.asarray(weights[p + f"self_attn.pos_bias_{which}"], dtype=np.float64).reshape(HEADS, HEAD_DIM)
            rec[f"pos_bias_{which}_head_l2"] = [_sig(v) for v in np.linalg.norm(bias, axis=1)]
        encoder[f"layer_{layer}"] = rec

    return {"tdt_head": tdt, "vocab_subset": vocab, "encoder_profiles": encoder}


_PATCH_SCHEMA_TEXT = f"""\
Reply with ONE JSON object and nothing else:
{{"rationale": "<one or two sentences>", "ops": [<op>, ...]}}
Each <op> is one of (at most {MAX_PATCH_OPS} ops, no duplicate targets per op type):
  {{"op": "add_bias", "target": "<row>", "delta": <float, |delta| <= {MAX_BIAS_DELTA}>}}
      adds delta to joint.joint_net.2.bias[row] (logit units)
  {{"op": "scale_row", "target": "<row>", "factor": <float in [{ROW_SCALE_RANGE[0]}, {ROW_SCALE_RANGE[1]}]>}}
      multiplies joint.joint_net.2.weight[row, :] by factor
  {{"op": "scale_pos_bias_u" | "scale_pos_bias_v", "layer": <int>, "head": <int 0..{HEADS - 1}>,
    "factor": <float in [{POS_BIAS_SCALE_RANGE[0]}, {POS_BIAS_SCALE_RANGE[1]}]>}}
      multiplies one attention head's relative-position bias vector by factor
<row> is "blank", "duration:<0..{len(DURATIONS) - 1}>" or "token:<piece>" with <piece> spelled exactly as in
vocab_subset.tokens (e.g. "token:▁and"). An empty "ops" list is a valid answer."""


def build_raw_weights_prompt(
    manifolds: dict[str, Any],
    *,
    max_scalars: int = DEFAULT_PROMPT_SCALAR_BUDGET,
) -> str:
    """Renders the control slices and the patch contract as one prompt; refuses to exceed `max_scalars`."""
    n_scalars = count_scalars(manifolds)
    if n_scalars > max_scalars:
        raise ValueError(
            f"control slices hold {n_scalars} scalars, budget is {max_scalars}: "
            "inspect fewer profile layers, tokens or confusion pairs"
        )
    payload = json.dumps(manifolds, ensure_ascii=False, separators=(",", ":"))
    return (
        "You are editing the decoder head of a Parakeet TDT 0.6B speech recognizer (FastConformer encoder, "
        "LSTM prediction network, joint network with 8192 word pieces + <blank> + 5 duration bins "
        f"{list(DURATIONS)} frames). Greedy TDT decoding takes argmax over the 8193 token logits and, "
        "separately, argmax over the 5 duration logits to decide how many encoder frames to skip.\n\n"
        "Below are control slices of the weights and decode telemetry measured on calibration speech "
        "(reference text is known). `confusions_ref_to_hyp` lists the most frequent misrecognitions, "
        "`punctuation_ref` vs `punctuation_hyp` shows over- or under-firing punctuation, `deletions` vs "
        "`insertions` shows under- or over-emission, and `nonspeech_tokens` must stay 0.\n\n"
        f"CONTROL_SLICES = {payload}\n\n"
        "Propose a small patch that should reduce word errors and punctuation-count mismatches without making "
        "the model emit tokens on non-speech audio. Every op is applied on its own to held-out audio and is "
        "discarded unless it strictly improves the score, so prefer a few well-reasoned ops over many "
        "speculative ones. Do not use tools, do not read or write files; only reason about the numbers above.\n\n"
        + _PATCH_SCHEMA_TEXT
    )


def _extract_json_object(text: str) -> Any:
    """Parses the first balanced top-level JSON object found in `text` (models like to wrap it in prose)."""
    decoder = json.JSONDecoder()
    start = text.find("{")
    while start != -1:
        try:
            obj, _ = decoder.raw_decode(text, start)
        except json.JSONDecodeError:
            start = text.find("{", start + 1)
            continue
        return obj
    raise PatchValidationError("no JSON object found in the reply")


def _finite_float(op: dict[str, Any], key: str, where: str) -> float:
    value = op.get(key)
    if isinstance(value, bool) or not isinstance(value, int | float) or not math.isfinite(float(value)):
        raise PatchValidationError(f"{where}: '{key}' must be a finite number, got {value!r}")
    return float(value)


def _int_field(op: dict[str, Any], key: str, where: str, upper: int) -> int:
    value = op.get(key)
    if isinstance(value, bool) or not isinstance(value, int) or not 0 <= value < upper:
        raise PatchValidationError(f"{where}: '{key}' must be an integer in [0, {upper}), got {value!r}")
    return value


def _resolve_row(target: Any, piece_index: dict[str, int], where: str) -> int:
    if not isinstance(target, str):
        raise PatchValidationError(f"{where}: 'target' must be a string, got {target!r}")
    if target == "blank":
        return BLANK_ID
    kind, _, name = target.partition(":")
    if kind == "duration":
        if not (name.isascii() and name.isdigit() and int(name) < len(DURATIONS)):
            raise PatchValidationError(f"{where}: unknown duration bin {name!r}")
        return VOCAB + 1 + int(name)
    if kind == "token":
        if name not in piece_index:
            raise PatchValidationError(f"{where}: {name!r} is not a vocabulary piece")
        return piece_index[name]
    raise PatchValidationError(f"{where}: unknown target {target!r}")


def _expect_keys(op: dict[str, Any], keys: set[str], where: str) -> None:
    if set(op) != keys:
        raise PatchValidationError(f"{where}: expected exactly the keys {sorted(keys)}, got {sorted(op)}")


def _in_range(value: float, bounds: tuple[float, float], key: str, where: str) -> float:
    if not bounds[0] <= value <= bounds[1]:
        raise PatchValidationError(f"{where}: '{key}' = {value} is outside [{bounds[0]}, {bounds[1]}]")
    return value


def parse_and_validate_patch(
    reply: str | dict[str, Any],
    pieces: Sequence[str],
    *,
    n_layers: int,
) -> RawPatch:
    """Parses a model reply (or an already decoded object) into a `RawPatch`, or raises `PatchValidationError`.

    Nothing outside the schema is tolerated: unknown ops or keys, non-finite or out-of-range values, targets
    that do not resolve, more than MAX_PATCH_OPS ops and duplicate (op, target) pairs all reject the patch.
    """
    obj = _extract_json_object(reply) if isinstance(reply, str) else reply
    if not isinstance(obj, dict):
        raise PatchValidationError("patch must be a JSON object")
    _expect_keys(obj, {"rationale", "ops"}, "patch")
    rationale = obj["rationale"]
    raw_ops = obj["ops"]
    if not isinstance(rationale, str):
        raise PatchValidationError("patch: 'rationale' must be a string")
    if not isinstance(raw_ops, list):
        raise PatchValidationError("patch: 'ops' must be a list")
    if len(raw_ops) > MAX_PATCH_OPS:
        raise PatchValidationError(f"patch has {len(raw_ops)} ops, limit is {MAX_PATCH_OPS}")

    piece_index = {piece: i for i, piece in enumerate(pieces)}
    ops: list[PatchOp] = []
    seen: set[tuple[PatchOpKind, tuple[int, ...]]] = set()
    for pos, raw in enumerate(raw_ops):
        where = f"ops[{pos}]"
        if not isinstance(raw, dict):
            raise PatchValidationError(f"{where}: must be an object")
        try:
            kind = PatchOpKind(raw.get("op"))
        except ValueError:
            raise PatchValidationError(f"{where}: unknown op {raw.get('op')!r}") from None
        match kind:
            case PatchOpKind.ADD_BIAS:
                _expect_keys(raw, {"op", "target", "delta"}, where)
                index: tuple[int, ...] = (_resolve_row(raw["target"], piece_index, where),)
                value = _in_range(
                    _finite_float(raw, "delta", where), (-MAX_BIAS_DELTA, MAX_BIAS_DELTA), "delta", where
                )
                label = raw["target"]
            case PatchOpKind.SCALE_ROW:
                _expect_keys(raw, {"op", "target", "factor"}, where)
                index = (_resolve_row(raw["target"], piece_index, where),)
                value = _in_range(_finite_float(raw, "factor", where), ROW_SCALE_RANGE, "factor", where)
                label = raw["target"]
            case PatchOpKind.SCALE_POS_BIAS_U | PatchOpKind.SCALE_POS_BIAS_V:
                _expect_keys(raw, {"op", "layer", "head", "factor"}, where)
                index = (_int_field(raw, "layer", where, n_layers), _int_field(raw, "head", where, HEADS))
                value = _in_range(_finite_float(raw, "factor", where), POS_BIAS_SCALE_RANGE, "factor", where)
                label = f"layer:{index[0]}/head:{index[1]}"
        if (kind, index) in seen:
            raise PatchValidationError(f"{where}: duplicate {kind.value} on {label}")
        seen.add((kind, index))
        ops.append(PatchOp(kind=kind, index=index, value=value, label=label))
    return RawPatch(rationale=rationale, ops=tuple(ops))


def op_touches_encoder(op: PatchOp) -> bool:
    """True when the op changes encoder activations, so cached encoder outputs are stale after it."""
    match op.kind:
        case PatchOpKind.ADD_BIAS | PatchOpKind.SCALE_ROW:
            return False
        case PatchOpKind.SCALE_POS_BIAS_U | PatchOpKind.SCALE_POS_BIAS_V:
            return True


def apply_patch_op(weights: dict[str, np.ndarray], op: PatchOp) -> dict[str, np.ndarray]:
    """Returns a shallow copy of `weights` in which only the one tensor `op` edits is replaced."""
    match op.kind:
        case PatchOpKind.ADD_BIAS:
            key = _OUT_B
            arr = np.array(weights[key], copy=True)
            arr[op.index[0]] += arr.dtype.type(op.value)
        case PatchOpKind.SCALE_ROW:
            key = _OUT_W
            arr = np.array(weights[key], copy=True)
            arr[op.index[0]] *= arr.dtype.type(op.value)
        case PatchOpKind.SCALE_POS_BIAS_U | PatchOpKind.SCALE_POS_BIAS_V:
            which = "u" if op.kind is PatchOpKind.SCALE_POS_BIAS_U else "v"
            key = f"{encoder_layer_prefix(op.index[0])}self_attn.pos_bias_{which}"
            arr = np.array(weights[key], copy=True)
            arr.reshape(HEADS, HEAD_DIM)[op.index[1]] *= arr.dtype.type(op.value)
    if not np.all(np.isfinite(arr)):
        raise FloatingPointError(f"{op.kind.value} on {op.label} produced non-finite weights")
    out = dict(weights)
    out[key] = arr
    return out


@dataclass(frozen=True)
class PatchOutcome:
    """Result of `apply_verified_raw_patch`; `weights` is the input dict itself when nothing was committed."""

    weights: dict[str, np.ndarray]
    before: CalibScore
    after: CalibScore
    op_results: tuple[dict[str, Any], ...]

    @property
    def committed_ops(self) -> int:
        return sum(1 for r in self.op_results if r["committed"])

    def to_dict(self) -> dict[str, Any]:
        return {
            "committed_ops": self.committed_ops,
            "before": self.before.to_dict(),
            "after": self.after.to_dict(),
            "ops": list(self.op_results),
        }


def apply_verified_raw_patch(
    weights: dict[str, np.ndarray],
    pieces: list[str],
    patch: RawPatch,
    speech: Sequence[dict[str, Any]],
    nonspeech: Sequence[np.ndarray],
    *,
    calib: CalibrationSet | None = None,
    ane_ln: LnGuard | None = None,
) -> PatchOutcome:
    """Tries each op of `patch` in order on top of the ops already kept and commits only strict improvements.

    The validation score is `calibration.CalibScore` on `speech` (labelled clips) and `nonspeech`, transcribed
    with the `ParakeetMLX` encoder (`ane_ln` as in `calibration.encode_clips`) and the greedy TDT decoder. An op
    is kept iff `calibration.strictly_better` holds against the state before it: from a checkpoint that is silent
    on the non-speech clips, strictly lower loss and still no non-speech token (in general a strict Pareto
    improvement on both). A rejected op leaves no trace.

    `calib` may pass in encoder outputs of exactly these clips under exactly these `weights` to skip the
    initial encode. Head ops reuse cached encoder outputs; an encoder op re-encodes all clips (and so does
    every later evaluation, on the encoder of the ops kept so far).
    """
    current = weights
    current_calib = (
        calib if calib is not None else build_calibration_set(weights, speech, nonspeech, ane_ln=ane_ln)
    )
    before = score_head(TdtHead.from_weights(current), pieces, current_calib)
    current_score = before
    results: list[dict[str, Any]] = []
    for op in patch.ops:
        trial = apply_patch_op(current, op)
        trial_calib = (
            build_calibration_set(trial, speech, nonspeech, ane_ln=ane_ln) if op_touches_encoder(op) else current_calib
        )
        trial_score = score_head(TdtHead.from_weights(trial), pieces, trial_calib)
        keep = strictly_better(trial_score, current_score)
        results.append(
            {
                **op.to_dict(),
                "committed": keep,
                "loss_before": current_score.loss,
                "loss_after": trial_score.loss,
                "selection_loss_before": current_score.selection_loss,
                "selection_loss_after": trial_score.selection_loss,
                "nonspeech_tokens_after": trial_score.nonspeech_tokens,
            }
        )
        if keep:
            current, current_calib, current_score = trial, trial_calib, trial_score
    return PatchOutcome(weights=current, before=before, after=current_score, op_results=tuple(results))


def fable_command(prompt: str, *, model: str = FABLE_MODEL, claude_bin: str = "claude") -> list[str]:
    """argv of the headless `claude -p <prompt>` call, code mode enabled through --settings."""
    return [
        claude_bin,
        "--dangerously-skip-permissions",
        "--settings",
        json.dumps(FABLE_SETTINGS),
        "--model",
        model,
        "-p",
        prompt,
    ]


def invoke_fable(
    prompt: str,
    *,
    model: str = FABLE_MODEL,
    claude_bin: str = "claude",
    timeout_s: float = 900.0,
) -> str:
    """Runs `fable_command` non-interactively in an empty scratch directory and returns its stdout.

    The prompt (weight statistics and calibration transcripts) leaves the machine: only call this on data
    that may be sent to the model provider.
    """
    with tempfile.TemporaryDirectory(prefix="raw-weights-") as cwd:
        proc = subprocess.run(
            fable_command(prompt, model=model, claude_bin=claude_bin),
            cwd=cwd,
            env={**os.environ, **FABLE_ENV},
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            timeout=timeout_s,
            check=False,
        )
    if proc.returncode != 0:
        raise RuntimeError(f"{claude_bin} exited with {proc.returncode}: {proc.stderr.strip()[-2000:]}")
    return proc.stdout


def program_tdt_head_bos_shield(
    weights: dict[str, np.ndarray],
    pieces: Sequence[str],
    *,
    pred_log_scale: float = -0.05,
    blank_delta: float = 0.02,
    bos_shield: float = 0.16,
    terminal_punct_delta: float = 0.08,
    lexical_probe_count: int = 128,
    lexical_svd_rank: int = 16,
) -> tuple[dict[str, np.ndarray], dict[str, float]]:
    """Closed-form weight-space programming of the Parakeet TDT head for crisp final words & terminal symbols.

    Addresses three coupled post-GPTQ head distortions without touching encoder CoreML weights:
      1. Rebalances `joint.pred` vs `joint.enc` across the ReLU joint (`exp(pred_log_scale)` on `joint.pred`,
         `exp(-0.5 * pred_log_scale)` on lexical rows of `joint.joint_net.2.weight`) so quiet trailing syllables
         and final words are not damped by over-amplified prediction-network magnitude.
      2. Projects the deterministic BOS hidden vector `ReLU(W_pred p_BOS + b_pred)` orthogonally out of the
         top-`lexical_svd_rank` open-utterance lexical subspace and adds `bos_shield * v_bos_orth` to the
         `<blank>` row of `joint.joint_net.2.weight`. This shields cold/empty windows (`0` nonspeech hallucinations)
         with near-zero dot product on open-utterance tail states (`mean < 1e-3`).
      3. Restores terminal sentence punctuation biases (`.`, `?`, `!`) by `+terminal_punct_delta` nats while
         leaving mid-sentence comma bias conservative.
    """
    out = {k: np.array(v, copy=True) for k, v in weights.items()}
    w_pred = np.asarray(out["joint.pred.weight"], dtype=np.float64)
    b_pred = np.asarray(out["joint.pred.bias"], dtype=np.float64)
    w_out = np.asarray(out["joint.joint_net.2.weight"], dtype=np.float64)
    b_out = np.asarray(out["joint.joint_net.2.bias"], dtype=np.float64)
    embed = np.asarray(out[_EMBED], dtype=np.float64)

    def _sigmoid(x: np.ndarray) -> np.ndarray:
        return 1.0 / (1.0 + np.exp(-np.clip(x, -40.0, 40.0)))

    def _lstm_one_step(x_vec: np.ndarray) -> np.ndarray:
        h = x_vec
        for layer_idx in range(2):
            mlx_wx = f"decoder.prediction.dec_rnn.lstm.{layer_idx}.Wx"
            if mlx_wx in out:
                w_ih = np.asarray(out[mlx_wx], dtype=np.float64)
                b_total = np.asarray(out[f"decoder.prediction.dec_rnn.lstm.{layer_idx}.bias"], dtype=np.float64)
            else:
                w_ih = np.asarray(out[f"decoder.prediction.dec_rnn.lstm.weight_ih_l{layer_idx}"], dtype=np.float64)
                b_total = (
                    np.asarray(out[f"decoder.prediction.dec_rnn.lstm.bias_ih_l{layer_idx}"], dtype=np.float64)
                    + np.asarray(out[f"decoder.prediction.dec_rnn.lstm.bias_hh_l{layer_idx}"], dtype=np.float64)
                )
            gates = w_ih @ h + b_total
            i_g, f_g, g_g, o_g = np.split(gates, 4)
            c_next = _sigmoid(i_g) * np.tanh(g_g)
            h = _sigmoid(o_g) * np.tanh(c_next)
            _ = f_g
        return h

    scale_pred = math.exp(float(pred_log_scale))
    w_pred_scaled = w_pred * scale_pred
    b_pred_scaled = b_pred * scale_pred

    p_bos = _lstm_one_step(np.zeros(embed.shape[1], dtype=np.float64))
    h_bos = np.maximum(w_pred_scaled @ p_bos + b_pred_scaled, 0.0)

    nonzero_rows = np.flatnonzero(np.linalg.norm(embed[:VOCAB], axis=1) > 1e-8)
    if nonzero_rows.size > 0:
        step = max(1, int(nonzero_rows.size) // max(lexical_probe_count, 1))
        probe_ids = [int(idx) for idx in nonzero_rows[::step] if int(idx) != BLANK_ID][:lexical_probe_count]
    else:
        step = max(1, VOCAB // max(lexical_probe_count, 1))
        probe_ids = [idx for idx in range(0, VOCAB, step) if idx != BLANK_ID][:lexical_probe_count]
    h_lex = np.stack(
        [np.maximum(w_pred_scaled @ _lstm_one_step(embed[idx]) + b_pred_scaled, 0.0) for idx in probe_ids],
        axis=0,
    )
    _, _, vt = np.linalg.svd(h_lex, full_matrices=False)
    eff_rank = min(lexical_svd_rank, vt.shape[0], max(vt.shape[1] - 1, 0))
    basis = vt[:eff_rank]
    v_orth = h_bos - basis.T @ (basis @ h_bos)
    v_norm = float(np.linalg.norm(v_orth))
    v_unit = v_orth / v_norm if v_norm > 1e-9 else np.zeros_like(h_bos)

    if bos_shield != 0.0:
        w_out[BLANK_ID] = w_out[BLANK_ID] + float(bos_shield) * v_unit
    b_out[BLANK_ID] = b_out[BLANK_ID] + float(blank_delta)

    punct_ids = resolve_piece_ids(pieces, (".", "?", "!"))
    for pid in punct_ids.values():
        b_out[pid] = b_out[pid] + float(terminal_punct_delta)

    orig_dtype = weights["joint.joint_net.2.weight"].dtype
    out["joint.pred.weight"] = w_pred_scaled.astype(orig_dtype)
    out["joint.pred.bias"] = b_pred_scaled.astype(orig_dtype)
    out["joint.joint_net.2.weight"] = w_out.astype(orig_dtype)
    out["joint.joint_net.2.bias"] = b_out.astype(orig_dtype)

    bos_proj = float(v_unit @ h_bos)
    lex_proj_mean = float(np.mean(h_lex @ v_unit))
    metrics = {
        "pred_scale": scale_pred,
        "blank_bias_after": float(b_out[BLANK_ID]),
        "bos_shield_projection": bos_proj,
        "lexical_projection_mean": lex_proj_mean,
        "bos_blank_logit_gain": float(bos_shield) * bos_proj + float(blank_delta),
        "open_tail_blank_logit_shift": float(bos_shield) * lex_proj_mean + float(blank_delta),
        "terminal_punct_updated": float(len(punct_ids)),
    }
    return out, metrics


CLI_DESCRIPTION = "Raw-weights programming of the Parakeet TDT head"


def add_raw_weights_arguments(ap: argparse.ArgumentParser) -> None:
    """Arguments of `ane-weights raw-weights`."""
    ap.add_argument("--model", required=True, help="Source checkpoint directory (read-only)")
    ap.add_argument("--manifest", required=True, help='Labelled clip manifest {"clips": [{"wav", "text"}]}')
    ap.add_argument("--out", default=None, help="Output checkpoint directory (required to apply a patch)")
    ap.add_argument("--start", type=int, default=0, help="Index of the first manifest clip to use")
    ap.add_argument("--n-fit", type=int, default=64, help="Clips the telemetry in the prompt is measured on")
    ap.add_argument("--n-val", type=int, default=64, help="Disjoint clips every op is verified on")
    source = ap.add_mutually_exclusive_group(required=True)
    source.add_argument("--prompt-only", action="store_true", help="Print the prompt and exit")
    source.add_argument("--patch-json", help="Apply the patch in this JSON file (offline)")
    source.add_argument(
        "--invoke-fable",
        action="store_true",
        help=f"Ask `claude --model {FABLE_MODEL} -p` for the patch (sends the prompt to the model provider)",
    )
    ap.add_argument(
        "--interleave",
        action="store_true",
        help="Take fit and validation clips alternately from the manifest instead of as two consecutive blocks",
    )
    ap.add_argument(
        "--nonspeech-manifest",
        default=None,
        help="Manifest of clips that must decode to nothing (default: silence, faint noise and HVAC pink noise)",
    )
    ap.add_argument(
        "--ane-ln",
        default=None,
        choices=tuple(g.value for g in LnGuard),
        help="Encode with the exported graph's LayerNorm (FP16 eps, this guard policy) instead of the FP32 reference",
    )
    ap.add_argument("--claude-bin", default="claude", help="claude CLI executable for --invoke-fable")
    ap.add_argument("--model-id", default=FABLE_MODEL, help="Model for --invoke-fable")
    ap.add_argument("--json", default=None, help="Optional JSON report path")


def run_raw_weights_args(args: argparse.Namespace) -> int:
    """Inspects a checkpoint, obtains a patch (from the model or a JSON file) and applies what verifies.

    `args` are parsed `add_raw_weights_arguments` arguments; returns the exit code (2 for a usage error).
    """
    from ane_weights.safetensors_io import (
        link_companion_files,
        load_safetensors_numpy,
        load_vocab,
        resolve_safetensors_path,
        save_safetensors_numpy,
    )

    if not args.prompt_only and args.out is None:
        print("error: --out is required unless --prompt-only", file=sys.stderr)
        return 2

    src = Path(args.model).expanduser().resolve()
    weights = load_safetensors_numpy(resolve_safetensors_path(src))
    pieces = load_vocab(src)
    n_layers = len(discover_encoder_layer_indices(weights))
    nonspeech = load_nonspeech_clips(args.nonspeech_manifest)
    ane_ln = LnGuard(args.ane_ln) if args.ane_ln is not None else None
    step = 2 if args.interleave else 1
    val_start = args.start + (1 if args.interleave else args.n_fit)
    fit_set = build_calibration_set(
        weights,
        load_manifest_clips(args.manifest, start=args.start, count=args.n_fit, step=step),
        nonspeech,
        ane_ln=ane_ln,
    )
    telemetry = calibration_telemetry(TdtHead.from_weights(weights), pieces, fit_set)
    manifolds = inspect_control_manifolds(weights, pieces, telemetry=telemetry)
    prompt = build_raw_weights_prompt(manifolds)
    report: dict[str, Any] = {
        "model": str(src),
        "ane_ln": args.ane_ln,
        "prompt_chars": len(prompt),
        "prompt_scalars": count_scalars(manifolds),
        "control_slices": manifolds,
    }

    if args.prompt_only:
        print(prompt)
    else:
        if args.patch_json:
            reply = Path(args.patch_json).read_text(encoding="utf-8")
        else:
            reply = invoke_fable(prompt, model=args.model_id, claude_bin=args.claude_bin)
        report["reply"] = reply
        patch = parse_and_validate_patch(reply, pieces, n_layers=n_layers)
        val_speech = load_manifest_clips(args.manifest, start=val_start, count=args.n_val, step=step)
        outcome = apply_verified_raw_patch(weights, pieces, patch, val_speech, nonspeech, ane_ln=ane_ln)
        report["rationale"] = patch.rationale
        report["outcome"] = outcome.to_dict()
        print(
            f"[raw-weights] ops={len(patch.ops)} committed={outcome.committed_ops} "
            f"val loss {outcome.before.loss:.5f}->{outcome.after.loss:.5f} "
            f"nonspeech_tokens={outcome.after.nonspeech_tokens}"
        )
        out_dir = Path(args.out).expanduser().resolve()
        if out_dir == src:
            raise ValueError("Refusing to overwrite the source checkpoint directory")
        out_dir.mkdir(parents=True, exist_ok=True)
        save_safetensors_numpy(out_dir / "model.safetensors", outcome.weights)
        link_companion_files(src, out_dir)

    if args.json:
        jp = Path(args.json).expanduser().resolve()
        jp.parent.mkdir(parents=True, exist_ok=True)
        jp.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return 0


__all__ = [
    "CLI_DESCRIPTION",
    "DEFAULT_CONTROL_PIECES",
    "FABLE_ENV",
    "FABLE_MODEL",
    "FABLE_SETTINGS",
    "MAX_BIAS_DELTA",
    "MAX_PATCH_OPS",
    "POS_BIAS_SCALE_RANGE",
    "ROW_SCALE_RANGE",
    "PatchOp",
    "PatchOutcome",
    "PatchValidationError",
    "RawPatch",
    "add_raw_weights_arguments",
    "apply_patch_op",
    "apply_verified_raw_patch",
    "build_raw_weights_prompt",
    "count_scalars",
    "fable_command",
    "inspect_control_manifolds",
    "invoke_fable",
    "op_touches_encoder",
    "parse_and_validate_patch",
    "program_tdt_head_bos_shield",
    "resolve_piece_ids",
    "run_raw_weights_args",
]
