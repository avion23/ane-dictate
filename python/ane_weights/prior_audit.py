"""Weight-space vocabulary prior, blank-alignment, and non-speech trigger audit for Parakeet TDT."""

from __future__ import annotations

import argparse
import json
import re
import tempfile
import time
from pathlib import Path
from typing import Any

import mlx.core as mx
import numpy as np
from scipy.stats import rankdata

from ane_weights.audio import (
    build_acoustic_trigger_bank,
    compute_mel,
    embed_in_cold_window,
    read_wav_f32,
    synthesize_say,
)
from ane_weights.parakeet_ref import ParakeetMLX, _lstm_pred_step
from ane_weights.safetensors_io import (
    detokenize_words,
    find_filler_tokens,
    join_words,
    load_safetensors_numpy,
    load_vocab,
    resolve_safetensors_path,
)
from ane_weights.transforms import calibrate_filler_margins
from ane_weights.types import (
    BLANK_ID,
    DURATIONS,
    FILLER_CANDIDATES,
    HOP,
    JOINT_DIM,
    OUTPUTS,
    PRED_DIM,
    RATE,
    VOCAB,
    MagMode,
)

_NORM_TITLES: dict[str, str] = {
    "mr": "mister",
    "mrs": "missus",
    "dr": "doctor",
    "prof": "professor",
    "st": "saint",
}
_NORM_TITLE_RE = re.compile(r"\b(mr|mrs|dr|prof|st)\.('s)?(?=\s|$|[^\w])")
_SPELLING_EQUIV: dict[str, str] = {"ok": "okay", "recognising": "recognizing"}
_CONV_TARGET_WORDS: tuple[str, ...] = ("yeah", "okay", "oh", "thank", "mister")


def _joint_output(weights: dict[str, np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
    """Returns the FP64 joint output (weight [OUTPUTS, JOINT_DIM], bias [OUTPUTS]) after shape/finiteness checks.

    Every statistic below indexes rows as vocab | <blank> | durations; a checkpoint of another layout would
    otherwise be sliced into plausible but meaningless numbers.
    """
    out_w = np.asarray(weights["joint.joint_net.2.weight"], dtype=np.float64)
    out_b = np.asarray(weights["joint.joint_net.2.bias"], dtype=np.float64)
    if out_w.shape != (OUTPUTS, JOINT_DIM) or out_b.shape != (OUTPUTS,):
        raise ValueError(
            f"joint output: expected weight {(OUTPUTS, JOINT_DIM)} and bias {(OUTPUTS,)}, "
            f"got {out_w.shape} and {out_b.shape}"
        )
    if not (np.isfinite(out_w).all() and np.isfinite(out_b).all()):
        raise ValueError("joint output weights contain non-finite values")
    return out_w, out_b


def _cos_to_blank(out_w: np.ndarray) -> tuple[np.ndarray, np.ndarray, float]:
    """Returns (cos_blank[:VOCAB], vocab_norms[:VOCAB], blank_norm)."""
    vocab_w = out_w[:VOCAB]
    blank_w = out_w[BLANK_ID]
    vocab_norms = np.linalg.norm(vocab_w, axis=1)
    blank_norm = float(np.linalg.norm(blank_w))
    cos_blank = (vocab_w @ blank_w) / np.maximum(vocab_norms * blank_norm, 1e-12)
    return cos_blank, vocab_norms, blank_norm


def _blank_lstm_pred_vec(weights: dict[str, np.ndarray]) -> np.ndarray:
    """Runs the 2-layer LSTM + joint.pred on zero start embedding and zero (h, c)."""
    wx_list = [weights[f"decoder.prediction.dec_rnn.lstm.{i}.Wx"].astype(np.float64) for i in range(2)]
    wh_list = [weights[f"decoder.prediction.dec_rnn.lstm.{i}.Wh"].astype(np.float64) for i in range(2)]
    b_list = [weights[f"decoder.prediction.dec_rnn.lstm.{i}.bias"].astype(np.float64) for i in range(2)]
    pred_w = weights["joint.pred.weight"].astype(np.float64)
    pred_b = weights["joint.pred.bias"].astype(np.float64)
    h0 = np.zeros((2, PRED_DIM), dtype=np.float64)
    c0 = np.zeros((2, PRED_DIM), dtype=np.float64)
    pred_vec, _, _ = _lstm_pred_step(
        np.zeros(PRED_DIM, dtype=np.float64), h0, c0, wx_list, wh_list, b_list, pred_w, pred_b
    )
    return pred_vec


def _quantiles(vals: np.ndarray) -> dict[str, float]:
    """Summary distribution statistics for a 1D floating-point array."""
    v = np.asarray(vals, dtype=np.float64)
    if v.ndim != 1 or v.size == 0:
        raise ValueError(f"quantiles need a non-empty 1D array, got shape {v.shape}")
    return {
        "min": float(np.min(v)),
        "p5": float(np.percentile(v, 5)),
        "median": float(np.median(v)),
        "mean": float(np.mean(v)),
        "p95": float(np.percentile(v, 95)),
        "max": float(np.max(v)),
    }


def _rank_scores(scores: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Returns (descending_order_indices, 1based_ranks_by_id) for a 1D score array."""
    order = np.argsort(-np.asarray(scores, dtype=np.float64), kind="mergesort")
    ranks = np.empty(len(order), dtype=np.int64)
    ranks[order] = np.arange(1, len(order) + 1)
    return order, ranks


def _spearman_corr(a: np.ndarray, b: np.ndarray) -> float:
    """Spearman rank correlation of two equal-length 1D vectors: Pearson correlation of their average ranks.

    Ties share their average rank; ranking them by position instead would correlate any two vectors with
    tied runs (saturated or underflowed probabilities) through their index order. A constant vector has no
    rank variance, so the coefficient is undefined and reported as 0.0.
    """
    va, vb = np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64)
    if va.ndim != 1 or va.shape != vb.shape:
        raise ValueError(f"spearman needs two equal-length 1D vectors, got {va.shape} and {vb.shape}")
    if not (np.isfinite(va).all() and np.isfinite(vb).all()):
        raise ValueError("spearman inputs contain non-finite values")
    if va.size < 2:
        return 0.0
    ra, rb = rankdata(va, method="average"), rankdata(vb, method="average")
    fa = ra - np.mean(ra)
    fb = rb - np.mean(rb)
    denom = float(np.linalg.norm(fa) * np.linalg.norm(fb))
    return float(np.clip(np.dot(fa, fb) / denom, -1.0, 1.0)) if denom > 0.0 else 0.0


def _peak_nonblank_margin(init_logits: np.ndarray) -> float | None:
    """Max over frames of (best vocab logit - <blank> logit); None when there are no frames."""
    logits = np.asarray(init_logits)
    if len(logits) == 0:
        return None
    return float(np.max(np.max(logits[:, :VOCAB], axis=-1) - logits[:, BLANK_ID]))


def _finite_median(vals: list[float | None]) -> float | None:
    """Median of the defined finite entries; None when there are none (keeps reports valid JSON)."""
    finite = [v for v in vals if v is not None and np.isfinite(v)]
    return float(np.median(finite)) if finite else None


def _wer_pct(errors: int, ref_words: int) -> float | None:
    """Word error rate in percent; undefined (None) without reference words."""
    return round(100.0 * errors / ref_words, 2) if ref_words > 0 else None


def _piece_records(
    indices: np.ndarray,
    pieces: list[str],
    ranks: np.ndarray,
    columns: dict[str, np.ndarray],
) -> list[dict[str, Any]]:
    """Builds JSON-friendly token records for selected vocabulary indices."""
    rows: list[dict[str, Any]] = []
    for idx in indices:
        i = int(idx)
        rec: dict[str, Any] = {"id": i, "piece": pieces[i], "rank": int(ranks[i])}
        for name, arr in columns.items():
            rec[name] = float(arr[i])
        rows.append(rec)
    return rows


def _summarize_ranked_metric(
    scores: np.ndarray,
    pieces: list[str],
    columns: dict[str, np.ndarray],
    *,
    top_k: int = 25,
    bottom_k: int = 15,
) -> tuple[dict[str, Any], np.ndarray]:
    """Summarizes quantiles plus top-K and bottom-K records for one per-vocab metric."""
    order, ranks = _rank_scores(scores)
    top_idx = order[:top_k]
    bot_idx = order[-bottom_k:][::-1] if bottom_k > 0 else np.empty(0, dtype=np.int64)
    summary = {
        "stats": _quantiles(scores),
        "top": _piece_records(top_idx, pieces, ranks, columns),
        "bottom": _piece_records(bot_idx, pieces, ranks, columns),
    }
    return summary, ranks


def _softmax_vocab_plus_blank(logits_2d: np.ndarray) -> np.ndarray:
    """Computes exact FP64 softmax over token IDs 0..VOCAB (inclusive of <blank>)."""
    lv = np.asarray(logits_2d[:, : VOCAB + 1], dtype=np.float64)
    shifted = lv - np.max(lv, axis=-1, keepdims=True)
    ex = np.exp(shifted)
    return ex / np.sum(ex, axis=-1, keepdims=True)


def _normalize_words(text: str, *, canonical: bool = False) -> list[str]:
    """Tokenizes text into raw lowercase words or canonical ITN-expanded English words."""
    t = text.lower().replace("\u2019", "'").replace("\u2018", "'")
    if canonical:
        t = _NORM_TITLE_RE.sub(lambda m: _NORM_TITLES[m.group(1)] + (m.group(2) or " "), t)
    t = re.sub(r"[^\w\s']", " ", t)
    out: list[str] = []
    for raw in t.split():
        tok = raw.strip("'") if canonical else raw
        if not tok:
            continue
        if canonical and tok in _NORM_TITLES:
            out.append(_NORM_TITLES[tok])
        elif canonical:
            out.append(_SPELLING_EQUIV.get(tok, tok))
        else:
            out.append(tok)
    return out


def _edit_distance(ref: list[str], hyp: list[str]) -> int:
    """Word-level Levenshtein distance for WER calculation."""
    n, m = len(ref), len(hyp)
    prev = list(range(m + 1))
    for i in range(1, n + 1):
        curr = [i] + [0] * m
        ri = ref[i - 1]
        for j in range(1, m + 1):
            if ri == hyp[j - 1]:
                curr[j] = prev[j - 1]
            else:
                curr[j] = 1 + min(prev[j], curr[j - 1], prev[j - 1])
        prev = curr
    return prev[m]


def inspect_joint_and_embed_priors(
    weights: dict[str, np.ndarray],
    pieces: list[str],
    *,
    top_k: int = 25,
    bottom_k: int = 15,
) -> dict[str, Any]:
    """Ranks all 8,192 vocabulary pieces by joint bias b_v, <blank> cosine alignment, and embedding norms."""
    if len(pieces) != VOCAB:
        raise ValueError(f"Expected {VOCAB} vocab pieces, got {len(pieces)}")

    out_w, out_b = _joint_output(weights)
    embed_w = weights["decoder.prediction.embed.weight"].astype(np.float64)
    if embed_w.ndim != 2 or embed_w.shape[0] <= BLANK_ID:
        raise ValueError(f"embedding: expected at least {BLANK_ID + 1} rows, got shape {embed_w.shape}")

    vocab_b = out_b[:VOCAB]
    cos_blank, vocab_norms, blank_norm = _cos_to_blank(out_w)

    vocab_emb = embed_w[:VOCAB]
    emb_norms = np.linalg.norm(vocab_emb, axis=1)
    mean_emb = np.mean(vocab_emb, axis=0)

    cols = {
        "b_v": vocab_b,
        "w_norm": vocab_norms,
        "cos_to_blank": cos_blank,
        "embed_norm": emb_norms,
    }
    bias_summary, bias_ranks = _summarize_ranked_metric(vocab_b, pieces, cols, top_k=top_k, bottom_k=bottom_k)
    cos_summary, cos_ranks = _summarize_ranked_metric(cos_blank, pieces, cols, top_k=top_k, bottom_k=bottom_k)

    fillers = find_filler_tokens(pieces)
    filler_table: list[dict[str, Any]] = []
    for tok in FILLER_CANDIDATES:
        idx = fillers.get(tok)
        if idx is None or idx >= VOCAB:
            continue
        filler_table.append(
            {
                "piece": tok,
                "id": int(idx),
                "b_v": float(vocab_b[idx]),
                "b_v_rank": int(bias_ranks[idx]),
                "w_norm": float(vocab_norms[idx]),
                "cos_to_blank": float(cos_blank[idx]),
                "cos_blank_rank": int(cos_ranks[idx]),
                "embed_norm": float(emb_norms[idx]),
            }
        )

    duration_outputs = [
        {
            "duration": int(dur),
            "id": int(BLANK_ID + 1 + offset),
            "bias": float(out_b[BLANK_ID + 1 + offset]),
            "w_norm": float(np.linalg.norm(out_w[BLANK_ID + 1 + offset])),
        }
        for offset, dur in enumerate(DURATIONS)
    ]

    return {
        "vocab_size": VOCAB,
        "blank_output": {
            "id": BLANK_ID,
            "bias": float(out_b[BLANK_ID]),
            "w_norm": blank_norm,
            "embed_max_abs": float(np.max(np.abs(embed_w[BLANK_ID]))),
        },
        "duration_outputs": duration_outputs,
        "embed_stats": {
            "vocab_norm_stats": _quantiles(emb_norms),
            "mean_embedding_norm": float(np.linalg.norm(mean_emb)),
        },
        "unconditional_bias_ranking": bias_summary,
        "cos_to_blank_ranking": cos_summary,
        "filler_candidates": filler_table,
    }


def evaluate_zero_encoder_blank_state(
    weights: dict[str, np.ndarray],
    pieces: list[str],
    *,
    top_k: int = 25,
) -> dict[str, Any]:
    """Computes exact vocab probabilities under blank LSTM start state and zero encoder inputs."""
    enc_b = np.asarray(weights["joint.enc.bias"], dtype=np.float64)
    if enc_b.shape != (JOINT_DIM,) or not np.isfinite(enc_b).all():
        raise ValueError(f"joint.enc.bias: expected finite shape {(JOINT_DIM,)}, got {enc_b.shape}")
    out_w, out_b = _joint_output(weights)
    pred_vec = _blank_lstm_pred_vec(weights)

    states: dict[str, np.ndarray] = {
        "zero_enc_proj": np.zeros_like(pred_vec),
        "zero_encoder_hidden": enc_b,
    }
    fillers = find_filler_tokens(pieces)
    results: dict[str, Any] = {}

    for label, enc_vec in states.items():
        hidden = np.maximum(enc_vec + pred_vec, 0.0)
        logits = out_w @ hidden + out_b
        probs = _softmax_vocab_plus_blank(logits[None, :])[0]
        vocab_logits = logits[:VOCAB]
        vocab_probs = probs[:VOCAB]
        blank_logit = float(logits[BLANK_ID])
        margins = vocab_logits - blank_logit
        cols = {
            "logit": vocab_logits,
            "prob": vocab_probs,
            "margin_vs_blank": margins,
            "b_v": out_b[:VOCAB],
        }
        ranking, ranks = _summarize_ranked_metric(vocab_probs, pieces, cols, top_k=top_k, bottom_k=0)
        filler_rows = [
            {
                "piece": tok,
                "id": int(fillers[tok]),
                "rank": int(ranks[fillers[tok]]),
                "logit": float(vocab_logits[fillers[tok]]),
                "prob": float(vocab_probs[fillers[tok]]),
                "margin_vs_blank": float(margins[fillers[tok]]),
            }
            for tok in FILLER_CANDIDATES
            if tok in fillers and fillers[tok] < VOCAB
        ]
        results[label] = {
            "blank_logit": blank_logit,
            "blank_prob": float(probs[BLANK_ID]),
            "max_nonblank_margin": float(np.max(margins)),
            "top_vocab": ranking["top"],
            "filler_candidates": filler_rows,
            "duration_logits": [float(x) for x in logits[BLANK_ID + 1 :]],
        }

    return results


def evaluate_trigger_prior_distribution(
    model: ParakeetMLX,
    triggers: list[dict[str, Any]] | None = None,
    *,
    seed: int = 123,
    top_k: int = 25,
) -> dict[str, Any]:
    """Ranks all 8,192 vocab pieces by mean/max probability across cold-start & speech-anchored triggers."""
    bank = build_acoustic_trigger_bank(seed=42) if triggers is None else triggers
    if not bank:
        raise ValueError("trigger bank is empty")
    rng = np.random.default_rng(seed)

    with tempfile.TemporaryDirectory() as tmp:
        anchor_audio = synthesize_say(
            "I am speaking a clear three second sentence so the normalizer has real speech context.",
            Path(tmp) / "anchor.wav",
        )
    pause_gap = (rng.standard_normal(int(0.20 * RATE)) * (10.0 ** (-72.0 / 20.0))).astype(np.float32)

    all_cold_probs: list[np.ndarray] = []
    by_category_probs: dict[str, list[np.ndarray]] = {}
    trigger_rows: list[dict[str, Any]] = []
    cold_hallucinations = 0
    after_speech_hallucinations = 0
    cold_margins: list[float] = []
    ctx_margins: list[float | None] = []

    for item in bank:
        cold_audio, _, _ = embed_in_cold_window(item["audio"], rng, window_s=0.80)
        cold_res = model.transcribe(cold_audio, mag_mode=MagMode.L2)
        probs = _softmax_vocab_plus_blank(cold_res["init_logits"])
        all_cold_probs.append(probs)
        by_category_probs.setdefault(item["category"], []).append(probs)
        cold_margins.append(float(cold_res["peak_margin"]))
        if cold_res["text"].strip(".,!?;:- "):
            cold_hallucinations += 1

        ctx_audio = np.concatenate([anchor_audio, pause_gap, item["audio"]])
        ctx_start = len(anchor_audio) + len(pause_gap)
        ctx_res = model.transcribe(ctx_audio, mag_mode=MagMode.L2)
        ctx_tail_words = [
            tk
            for tk in ctx_res["tokens"]
            if tk["end_frame"] * HOP * 8 > ctx_start and tk["piece"].strip("\u2581.,!?;:-") != ""
        ]
        if ctx_tail_words:
            after_speech_hallucinations += 1
        ctx_enc_start = (ctx_start // HOP) // 8
        ctx_margin = _peak_nonblank_margin(ctx_res["init_logits"][ctx_enc_start:])
        ctx_margins.append(ctx_margin)

        trigger_rows.append(
            {
                "name": item["name"],
                "category": item["category"],
                "cold_text": cold_res["text"],
                "cold_peak_margin": float(cold_res["peak_margin"]),
                "cold_peak_piece": cold_res["peak_nonblank_piece"],
                "after_speech_word_count": len(ctx_tail_words),
                "after_speech_peak_margin": ctx_margin,
            }
        )

    stacked = np.concatenate(all_cold_probs, axis=0)
    if len(stacked) == 0:
        raise ValueError("cold-start triggers produced no encoder frames")
    mean_p = np.mean(stacked[:, :VOCAB], axis=0)
    max_p = np.max(stacked[:, :VOCAB], axis=0)
    b_v = np.array(model.joint_out_b[:VOCAB], dtype=np.float64)
    overall_cols = {"mean_prob": mean_p, "max_prob": max_p, "b_v": b_v}
    overall_rank, overall_ranks = _summarize_ranked_metric(
        mean_p, model.pieces, overall_cols, top_k=top_k, bottom_k=0
    )

    category_rankings: dict[str, Any] = {}
    for cat, plist in sorted(by_category_probs.items()):
        cp = np.concatenate(plist, axis=0)
        cat_mean = np.mean(cp[:, :VOCAB], axis=0)
        cat_max = np.max(cp[:, :VOCAB], axis=0)
        cat_rank, _ = _summarize_ranked_metric(
            cat_mean, model.pieces, {"mean_prob": cat_mean, "max_prob": cat_max}, top_k=10, bottom_k=0
        )
        category_rankings[cat] = {
            "blank_mean_prob": float(np.mean(cp[:, BLANK_ID])),
            "top_tokens": cat_rank["top"],
        }

    return {
        "num_triggers": len(bank),
        "cold_hallucinations": cold_hallucinations,
        "after_speech_word_hallucinations": after_speech_hallucinations,
        "cold_median_peak_margin": float(np.median(cold_margins)),
        "after_speech_median_peak_margin": _finite_median(ctx_margins),
        "cold_blank_mean_prob": float(np.mean(stacked[:, BLANK_ID])),
        "overall_cold_prob_ranking": overall_rank["top"],
        "overall_mean_prob_vector": mean_p,
        "overall_ranks_by_id": overall_ranks,
        "by_category": category_rankings,
        "triggers": trigger_rows,
    }


def _build_default_speech_clips(human_dir: Path | None) -> list[dict[str, Any]]:
    """Loads LibriSpeech human clips (if present) plus conversational/quiet speech clips."""
    clips: list[dict[str, Any]] = []
    if human_dir is not None and (human_dir / "manifest.json").is_file():
        manifest = json.loads((human_dir / "manifest.json").read_text("utf-8"))
        for entry in manifest:
            wav_path = Path(entry["wav"])
            if not wav_path.is_absolute() and not wav_path.is_file():
                wav_path = human_dir / wav_path
            clips.append(
                {
                    "id": entry["id"],
                    "subset": "librispeech",
                    "audio": read_wav_f32(wav_path),
                    "ref": entry["ref"],
                }
            )

    with tempfile.TemporaryDirectory() as tmp:
        tmp_dir = Path(tmp)
        conv_specs = (
            ("conv_0", "Yeah, okay, thank you for checking the mister and mumble handling."),
            ("conv_1", "Oh, I see, many people meet at the market tomorrow morning."),
            ("conv_2", "Thank you for this, yeah, that makes a really big difference."),
            ("dict_0", "I have been using local dictation for a while, and the quality should be much cleaner."),
        )
        for cid, txt in conv_specs:
            clips.append(
                {
                    "id": cid,
                    "subset": "conversational",
                    "audio": synthesize_say(txt, tmp_dir / f"{cid}.wav"),
                    "ref": txt,
                }
            )
        quiet = synthesize_say("Yeah, okay, thank you.", tmp_dir / "quiet_filler.wav")
        quiet = (quiet * (0.0125 / max(float(np.sqrt(np.mean(quiet**2))), 1e-6))).astype(np.float32)
        clips.append(
            {
                "id": "quiet_filler_speech",
                "subset": "conversational",
                "audio": quiet,
                "ref": "Yeah, okay, thank you.",
            }
        )
    return clips


def evaluate_prior_interventions(
    weights: dict[str, np.ndarray],
    pieces: list[str],
    speech_clips: list[dict[str, Any]],
    triggers: list[dict[str, Any]] | None = None,
    *,
    seed: int = 123,
) -> list[dict[str, Any]]:
    """Tests non-destructive marginal-bias, filler, and blank-margin edits on triggers and speech recall."""
    model = ParakeetMLX.from_weights(weights, pieces, dtype=mx.float32)
    bank = build_acoustic_trigger_bank(seed=42) if triggers is None else triggers
    rng = np.random.default_rng(seed)

    trig_enc: list[tuple[str, mx.array]] = []
    for item in bank:
        cold_audio, _, _ = embed_in_cold_window(item["audio"], rng, window_s=0.80)
        mel_np, _ = compute_mel(cold_audio, mag_mode=MagMode.L2)
        ep, _ = model.encode_all(mx.array(mel_np, dtype=mx.float32))
        mx.eval(ep)
        trig_enc.append((item["name"], ep))

    speech_enc: list[tuple[str, str, mx.array, str]] = []
    for clip in speech_clips:
        mel_np, _ = compute_mel(clip["audio"], mag_mode=MagMode.L2)
        ep, _ = model.encode_all(mx.array(mel_np, dtype=mx.float32))
        mx.eval(ep)
        speech_enc.append((clip["id"], clip["subset"], ep, clip["ref"]))

    orig_bias = weights["joint.joint_net.2.bias"].astype(np.float32).copy()
    med_bv = float(np.median(orig_bias[:VOCAB]))

    candidates: list[tuple[str, np.ndarray]] = [("baseline", orig_bias)]
    for bd in (0.5, 1.0, 2.0, 3.0, 4.0, 5.0):
        w2, _ = calibrate_filler_margins(weights, pieces, blank_delta=bd, filler_delta=0.0)
        candidates.append((f"blank_delta_+{bd}", w2["joint.joint_net.2.bias"]))
    for fd in (-0.5, -1.0, -2.0, -3.0, -5.0, -8.0):
        w2, _ = calibrate_filler_margins(weights, pieces, blank_delta=0.0, filler_delta=fd)
        candidates.append((f"filler_delta_{fd}", w2["joint.joint_net.2.bias"]))
    for bd, fd in ((1.0, -1.0), (1.5, -1.5), (2.0, -2.0)):
        w2, _ = calibrate_filler_margins(weights, pieces, blank_delta=bd, filler_delta=fd)
        candidates.append((f"blank_+{bd}_filler_{fd}", w2["joint.joint_net.2.bias"]))
    for tau in (0.25, 0.5, 1.0):
        b_shrink = orig_bias.copy()
        b_shrink[:VOCAB] = b_shrink[:VOCAB] - tau * (b_shrink[:VOCAB] - med_bv)
        candidates.append((f"bias_shrink_to_med_tau_{tau}", b_shrink))
    b_clamp = orig_bias.copy()
    b_clamp[:VOCAB] = np.minimum(b_clamp[:VOCAB], b_clamp[BLANK_ID])
    candidates.append(("clamp_bv_le_b_blank", b_clamp))

    baseline_texts: dict[str, str] = {}
    records: list[dict[str, Any]] = []

    for label, bias_vec in candidates:
        model.joint_out_b = mx.array(bias_vec, dtype=mx.float32)
        mx.eval(model.joint_out_b)

        trig_halluc = 0
        trig_word_toks = 0
        trig_margins: list[float | None] = []
        for _, ep in trig_enc:
            toks, init_logits = model.decode_greedy(ep)
            txt = join_words(detokenize_words(pieces, toks)).strip(".,!?;:- ")
            if txt:
                trig_halluc += 1
            trig_word_toks += sum(1 for tk in toks if pieces[tk["id"]].strip("\u2581.,!?;:-"))
            trig_margins.append(_peak_nonblank_margin(init_logits))

        raw_err = raw_ref = norm_err = norm_ref = 0
        exact_matches = 0
        word_matches = 0
        punct_chars = 0
        conv_target_hits = 0
        conv_target_ref = 0
        diffs: list[dict[str, str]] = []
        subset_errs: dict[str, list[int]] = {}

        for cid, subset, ep, ref in speech_enc:
            toks, _ = model.decode_greedy(ep)
            hyp = join_words(detokenize_words(pieces, toks))
            if label == "baseline":
                baseline_texts[cid] = hyp
            if hyp == baseline_texts[cid]:
                exact_matches += 1
            else:
                diffs.append({"id": cid, "baseline": baseline_texts[cid], "hyp": hyp})
            if _normalize_words(hyp, canonical=False) == _normalize_words(baseline_texts[cid], canonical=False):
                word_matches += 1
            punct_chars += sum(1 for ch in hyp if ch in ".,!?;:")

            rw, hw = _normalize_words(ref, canonical=False), _normalize_words(hyp, canonical=False)
            nrw, nhw = _normalize_words(ref, canonical=True), _normalize_words(hyp, canonical=True)
            if subset == "conversational":
                for tw in _CONV_TARGET_WORDS:
                    r_cnt = nrw.count(tw)
                    conv_target_ref += r_cnt
                    conv_target_hits += min(r_cnt, nhw.count(tw))
            re_cnt = _edit_distance(rw, hw)
            ne_cnt = _edit_distance(nrw, nhw)
            raw_err += re_cnt
            raw_ref += len(rw)
            norm_err += ne_cnt
            norm_ref += len(nrw)
            st = subset_errs.setdefault(subset, [0, 0, 0, 0])
            st[0] += re_cnt
            st[1] += len(rw)
            st[2] += ne_cnt
            st[3] += len(nrw)

        n_speech = max(len(speech_enc), 1)
        records.append(
            {
                "label": label,
                "cold_trigger_hallucinations": trig_halluc,
                "cold_trigger_total": len(trig_enc),
                "cold_trigger_word_tokens": trig_word_toks,
                "cold_trigger_median_margin": _finite_median(trig_margins),
                "speech_clips": len(speech_enc),
                "raw_speech_wer_pct": _wer_pct(raw_err, raw_ref),
                "normalized_speech_wer_pct": _wer_pct(norm_err, norm_ref),
                "punctuation_marks_emitted": punct_chars,
                "conversational_target_recall": (
                    round(conv_target_hits / conv_target_ref, 4) if conv_target_ref else None
                ),
                "subset_wer": {
                    sub: {
                        "raw_wer_pct": _wer_pct(v[0], v[1]),
                        "normalized_wer_pct": _wer_pct(v[2], v[3]),
                    }
                    for sub, v in subset_errs.items()
                },
                "exact_match_vs_baseline": exact_matches / n_speech,
                "word_match_vs_baseline": word_matches / n_speech,
                "changed_clips": diffs,
            }
        )

    return records


def run_prior_audit(
    model_dir: str | Path,
    *,
    human_dir: str | Path | None = None,
    include_interventions: bool = True,
) -> dict[str, Any]:
    """Runs the complete joint-prior, zero-state, trigger-bank, and recall-tradeoff audit."""
    t0 = time.perf_counter()
    model_path = Path(model_dir)
    st_path = resolve_safetensors_path(model_path)
    vocab_dir = model_path if model_path.is_dir() else st_path.parent
    weights = load_safetensors_numpy(st_path)
    pieces = load_vocab(vocab_dir)

    joint_embed = inspect_joint_and_embed_priors(weights, pieces)
    zero_state = evaluate_zero_encoder_blank_state(weights, pieces)
    model = ParakeetMLX.from_weights(weights, pieces, dtype=mx.float32)
    trigger_dist = evaluate_trigger_prior_distribution(model)

    mean_p = trigger_dist.pop("overall_mean_prob_vector")
    trigger_dist.pop("overall_ranks_by_id")

    out_w, out_b = _joint_output(weights)
    cos_blank, _, _ = _cos_to_blank(out_w)
    pred_vec = _blank_lstm_pred_vec(weights)
    z_logits = out_w @ np.maximum(pred_vec, 0.0) + out_b
    zero_probs = _softmax_vocab_plus_blank(z_logits[None, :])[0, :VOCAB]

    correlations = {
        "spearman_bv_vs_cos_blank": _spearman_corr(out_b[:VOCAB], cos_blank),
        "spearman_bv_vs_cold_trigger_mean_prob": _spearman_corr(out_b[:VOCAB], mean_p),
        "spearman_cos_blank_vs_cold_trigger_mean_prob": _spearman_corr(cos_blank, mean_p),
        "spearman_zero_enc_prob_vs_cold_trigger_mean_prob": _spearman_corr(zero_probs, mean_p),
    }

    interventions: list[dict[str, Any]] = []
    if include_interventions:
        resolved_human = Path(human_dir) if human_dir is not None else None
        speech_clips = _build_default_speech_clips(resolved_human)
        interventions = evaluate_prior_interventions(weights, pieces, speech_clips)

    return {
        "model_path": str(st_path),
        "joint_and_embed_priors": joint_embed,
        "zero_encoder_blank_state": zero_state,
        "trigger_prior_distribution": trigger_dist,
        "vocab_metric_correlations": correlations,
        "interventions": interventions,
        "elapsed_s": round(time.perf_counter() - t0, 3),
    }


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint for running the Parakeet prior-bias and trigger audit."""
    parser = argparse.ArgumentParser(description="Audit Parakeet joint priors, blank alignment, and filler drift.")
    parser.add_argument(
        "--model",
        default=str(Path.home() / "Library/Application Support/ane-dictate/parakeet"),
        help="Parakeet model directory.",
    )
    parser.add_argument("--human-dir", default=None, help="Optional LibriSpeech manifest directory.")
    parser.add_argument("--skip-interventions", action="store_true", help="Skip intervention sweep.")
    parser.add_argument("--json", help="Optional JSON output path.")
    args = parser.parse_args(argv)

    report = run_prior_audit(
        args.model,
        human_dir=args.human_dir,
        include_interventions=not args.skip_interventions,
    )
    td = report["trigger_prior_distribution"]
    zs = report["zero_encoder_blank_state"]["zero_enc_proj"]
    rho = report["vocab_metric_correlations"]["spearman_cos_blank_vs_cold_trigger_mean_prob"]
    print(
        f"[prior-audit] zero_enc_proj blank_p={zs['blank_prob']:.6f} | "
        f"cold_triggers={td['cold_hallucinations']}/{td['num_triggers']} | "
        f"after_speech_triggers={td['after_speech_word_hallucinations']}/{td['num_triggers']} | "
        f"spearman(cos_blank, trig_p)={rho:+.3f}"
    )
    if args.json:
        out_path = Path(args.json)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        # allow_nan=False: NaN/Infinity are not JSON; undefined statistics are reported as null instead.
        out_path.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        print(f"[prior-audit] Wrote JSON -> {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())


__all__ = [
    "evaluate_prior_interventions",
    "evaluate_trigger_prior_distribution",
    "evaluate_zero_encoder_blank_state",
    "inspect_joint_and_embed_priors",
    "main",
    "run_prior_audit",
]
