"""Acoustic trigger bank probing and differentiable mel perturbation search."""

from __future__ import annotations

import math
import tempfile
import time
from pathlib import Path
from typing import Any

import mlx.core as mx
import numpy as np

from ane_weights.audio import (
    build_acoustic_trigger_bank,
    embed_in_cold_window,
    read_wav_f32,
    slaney_center_freqs,
    synthesize_say,
)
from ane_weights.parakeet_ref import ParakeetMLX, relative_positions_mlx
from ane_weights.prior_audit import _finite_median
from ane_weights.safetensors_io import detokenize_words, join_words, token_label
from ane_weights.types import BLANK_ID, HOP, LAYERS, MELS, RATE, VOCAB, MagMode

_MEL_Z_KEYS = ("mel_rms_z", "mel_max_abs_z", "mel_pos_peak_z", "mel_mean_z")
_slaney_center_freqs = slaney_center_freqs


def _mel_z_stats(mel: np.ndarray) -> dict[str, float | None]:
    """RMS, max |z|, positive peak and mean of a normalized mel slice; all None for an empty slice."""
    x = np.asarray(mel, dtype=np.float64)
    if x.size == 0:
        return dict.fromkeys(_MEL_Z_KEYS)
    return {
        "mel_rms_z": float(np.sqrt(np.mean(x**2))),
        "mel_max_abs_z": float(np.max(np.abs(x))),
        "mel_pos_peak_z": float(np.max(x)),
        "mel_mean_z": float(np.mean(x)),
    }


def _ratio(num: float | None, den: float | None, floor: float = 1e-6) -> float | None:
    """num / max(den, floor); None when either side is undefined."""
    return None if num is None or den is None else num / max(den, floor)


def _diff(a: float | None, b: float | None) -> float | None:
    return None if a is None or b is None else a - b


def _tail_peak(logits: np.ndarray, pieces: list[str]) -> tuple[float | None, str]:
    """(max non-blank margin over frames, its best vocab piece); (None, "") when there are no frames."""
    if len(logits) == 0:
        return None, ""
    vocab = logits[:, :VOCAB]
    margins = np.max(vocab, axis=-1) - logits[:, BLANK_ID]
    peak_t = int(np.argmax(margins))
    return float(margins[peak_t]), pieces[int(np.argmax(vocab[peak_t]))]


def _resolve_piece(piece_idx: dict[str, int], *candidates: str) -> int:
    """Token id of the first candidate piece present in the vocabulary."""
    for piece in candidates:
        if piece in piece_idx:
            return piece_idx[piece]
    raise KeyError(f"none of the pieces {candidates} is in the vocabulary")


def optimize_mel_trigger(
    model: ParakeetMLX,
    target_id: int,
    target_name: str,
    steps: int = 120,
    lr: float = 0.05,
    l2_reg: float = 0.004,
) -> dict[str, Any]:
    """Differentiable MLX optimization over normalized mel [1, 80, 128] maximizing logit(target) - logit(blank)."""
    if not 0 <= target_id < VOCAB:
        raise ValueError(f"target_id {target_id} is not a vocabulary id in [0, {VOCAB})")
    if steps < 1:
        raise ValueError(f"steps must be at least 1, got {steps}")
    rng = np.random.default_rng(7)
    base_mel = mx.array((0.05 * rng.standard_normal((1, 80, MELS))).astype(np.float32))
    pred_vec = model.initial_pred_vec()
    pos = relative_positions_mlx(10, model.dtype)  # 80 mel frames -> 10 subsampled frames

    def loss_fn(delta: mx.array) -> tuple[mx.array, tuple[mx.array, mx.array]]:
        mel = base_mel + delta
        x = model.subsampling(mel)
        for l_idx in range(LAYERS):
            x, _, _, _, _ = model.forward_layer_deltas(l_idx, x, pos)
        enc_proj = model.project_joint_enc(x)
        logits = model.joint_logits(enc_proj, pred_vec)
        margins = logits[0, :, target_id] - logits[0, :, BLANK_ID]
        best_margin = mx.max(margins)
        reg = l2_reg * mx.mean(delta * delta)
        return -best_margin + reg, (best_margin, logits)

    val_and_grad = mx.value_and_grad(loss_fn)
    delta = mx.zeros_like(base_mel)
    m = mx.zeros_like(base_mel)
    v = mx.zeros_like(base_mel)
    b1, b2, eps = 0.9, 0.999, 1e-8
    best_margin_val = float("-inf")
    best_delta_np = np.zeros((1, 80, MELS), dtype=np.float32)

    for step_idx in range(1, steps + 1):
        (loss_val, (margin_val, _)), grad = val_and_grad(delta)
        # margin_val was measured at this delta, before the Adam step below replaces it.
        mx.eval(margin_val, grad)
        cur_m = float(margin_val)
        if not math.isfinite(cur_m):
            raise FloatingPointError(f"{target_name}: non-finite margin at step {step_idx}")
        if cur_m > best_margin_val:
            best_margin_val = cur_m
            best_delta_np = np.array(delta, dtype=np.float32)
        m = b1 * m + (1.0 - b1) * grad
        v = b2 * v + (1.0 - b2) * (grad * grad)
        m_hat = m / (1.0 - b1**step_idx)
        v_hat = v / (1.0 - b2**step_idx)
        delta = delta - lr * m_hat / (mx.sqrt(v_hat) + eps)
        mx.eval(delta, m, v, loss_val)

    opt_mel = np.array(base_mel, dtype=np.float32) + best_delta_np
    enc_opt, _ = model.encode_all(mx.array(opt_mel))
    mx.eval(enc_opt)
    tokens, _ = model.decode_greedy(enc_opt)
    text = join_words(detokenize_words(model.pieces, tokens))

    centers = _slaney_center_freqs()
    bin_energy = np.mean(best_delta_np[0] ** 2, axis=0)
    bin_signed = np.mean(best_delta_np[0], axis=0)
    top_bins = np.argsort(bin_energy)[::-1][:10]
    total_e = float(np.sum(bin_energy) + 1e-12)
    band_defs = [
        ("sub_bass_0_150", 0.0, 150.0),
        ("fundamental_150_400", 150.0, 400.0),
        ("low_mid_400_1000", 400.0, 1000.0),
        ("mid_1000_2500", 1000.0, 2500.0),
        ("presence_2500_5000", 2500.0, 5000.0),
        ("air_5000_8000", 5000.0, 8001.0),
    ]
    band_share = {
        bname: float(np.sum(bin_energy[(centers >= lo) & (centers < hi)]) / total_e)
        for bname, lo, hi in band_defs
    }
    return {
        "target_name": target_name,
        "target_id": target_id,
        "target_piece": token_label(model.pieces, target_id),
        "best_margin_logit_minus_blank": best_margin_val,
        "delta_l2": float(np.linalg.norm(best_delta_np)),
        "delta_rms": float(np.sqrt(np.mean(best_delta_np**2))),
        "decoded_text": text,
        "decoded_tokens": [{"id": tk["id"], "piece": model.pieces[tk["id"]], "prob": tk["prob"]} for tk in tokens],
        "top_mel_bins": [
            {
                "bin": int(b),
                "center_hz": round(float(centers[b]), 1),
                "energy_share": float(bin_energy[b] / total_e),
                "mean_signed": float(bin_signed[b]),
            }
            for b in top_bins
        ],
        "band_energy_shares": band_share,
    }


def run_probe_sounds(
    model_dir: str | Path,
    wav_path: str | Path | None = None,
    mag_mode: MagMode = MagMode.L2,
) -> dict[str, Any]:
    """Probes controlled non-speech triggers in cold-start vs speech-anchored windows plus mel triggers."""
    t0 = time.perf_counter()
    mode = MagMode(mag_mode)
    model = ParakeetMLX(Path(model_dir), dtype=mx.float32)

    with tempfile.TemporaryDirectory() as tmpdir:
        tmp = Path(tmpdir)
        if wav_path is not None:
            say_verify_audio = read_wav_f32(Path(wav_path))
            say_verify_expected = "<external_wav>"
        else:
            say_verify_expected = "Hello world, testing the acoustic weight space probe."
            say_verify_audio = synthesize_say(say_verify_expected, tmp / "verify.wav")
        say_anchor_audio = synthesize_say(
            "I am speaking a clear three second sentence so the normalizer has real speech context.",
            tmp / "anchor.wav",
        )

    verify_res = model.transcribe(say_verify_audio, mag_mode=mode)
    verify_l1 = model.transcribe(say_verify_audio, mag_mode=MagMode.L1)
    anchor_res = model.transcribe(say_anchor_audio, mag_mode=mode)

    bank = build_acoustic_trigger_bank(seed=42)
    rng = np.random.default_rng(123)
    pause_gap = (rng.standard_normal(int(0.20 * RATE)) * (10.0 ** (-72.0 / 20.0))).astype(np.float32)

    trigger_results: list[dict[str, Any]] = []
    cold_hallucinations = 0
    ctx_hallucinations = 0

    for item in bank:
        trig = item["audio"]
        cold_audio, trig_start, _ = embed_in_cold_window(trig, rng, window_s=0.80)
        cold_res = model.transcribe(cold_audio, mag_mode=mode)

        ctx_audio = np.concatenate([say_anchor_audio, pause_gap, trig])
        ctx_start_sample = len(say_anchor_audio) + len(pause_gap)
        ctx_res = model.transcribe(ctx_audio, mag_mode=mode)

        cold_trig_mel = cold_res["mel"][0][trig_start // HOP :]
        ctx_f0 = ctx_start_sample // HOP
        ctx_trig_mel = ctx_res["mel"][0][ctx_f0 : ctx_f0 + len(cold_trig_mel)]
        cold_z = _mel_z_stats(cold_trig_mel)
        ctx_z = _mel_z_stats(ctx_trig_mel)

        ctx_tail_tokens = [tk for tk in ctx_res["tokens"] if tk["end_frame"] * HOP * 8 > ctx_start_sample]
        ctx_tail_words = [tk for tk in ctx_tail_tokens if tk["piece"].strip("\u2581.,!?;:-") != ""]
        ctx_peak_margin, ctx_peak_piece = _tail_peak(ctx_res["init_logits"][ctx_f0 // 8 :], model.pieces)

        if cold_res["text"].strip(".,!?;:- "):
            cold_hallucinations += 1
        if ctx_tail_words:
            ctx_hallucinations += 1

        trigger_results.append(
            {
                "name": item["name"],
                "category": item["category"],
                "meta": item["meta"],
                "cold_start": {
                    "text": cold_res["text"],
                    "tokens": cold_res["tokens"],
                    "peak_margin": cold_res["peak_margin"],
                    "peak_piece": cold_res["peak_nonblank_piece"],
                    **cold_z,
                },
                "after_speech": {
                    "tail_tokens": ctx_tail_tokens,
                    "tail_word_tokens": ctx_tail_words,
                    "tail_peak_margin": ctx_peak_margin,
                    "tail_peak_piece": ctx_peak_piece,
                    **ctx_z,
                },
                "mel_norm_amplification": {
                    "rms_z_ratio": _ratio(cold_z["mel_rms_z"], ctx_z["mel_rms_z"]),
                    "max_abs_z_ratio": _ratio(cold_z["mel_max_abs_z"], ctx_z["mel_max_abs_z"]),
                    "mean_z_shift": _diff(cold_z["mel_mean_z"], ctx_z["mel_mean_z"]),
                    "pos_peak_z_diff": _diff(cold_z["mel_pos_peak_z"], ctx_z["mel_pos_peak_z"]),
                },
            }
        )

    piece_idx = {p: i for i, p in enumerate(model.pieces)}
    opt_targets = [
        ("Yeah (\u2581Ye)", _resolve_piece(piece_idx, "\u2581Yeah", "\u2581Ye")),
        ("Mm (\u2581hm)", _resolve_piece(piece_idx, "\u2581Mm", "\u2581hm")),
        ("Mm (\u2581M)", _resolve_piece(piece_idx, "\u2581M")),
        ("Okay (\u2581Okay)", _resolve_piece(piece_idx, "\u2581Okay")),
    ]
    mel_opt = [optimize_mel_trigger(model, tid, tname) for tname, tid in opt_targets]

    amp_ratios = [r["mel_norm_amplification"]["rms_z_ratio"] for r in trigger_results]
    mean_shifts = [r["mel_norm_amplification"]["mean_z_shift"] for r in trigger_results]
    pos_peak_diffs = [r["mel_norm_amplification"]["pos_peak_z_diff"] for r in trigger_results]
    cold_margins = [r["cold_start"]["peak_margin"] for r in trigger_results]
    ctx_margins = [r["after_speech"]["tail_peak_margin"] for r in trigger_results]

    return {
        "mag_mode": mode.value,
        "say_verification": {
            "expected": say_verify_expected,
            "transcribed_l2": verify_res["text"],
            "transcribed_l1": verify_l1["text"],
            "anchor_text": anchor_res["text"],
        },
        "summary": {
            "num_triggers": len(trigger_results),
            "cold_hallucinations": cold_hallucinations,
            "after_speech_word_hallucinations": ctx_hallucinations,
            "median_rms_z_amplification": _finite_median(amp_ratios),
            "max_rms_z_amplification": max((r for r in amp_ratios if r is not None), default=None),
            "median_mean_z_shift": _finite_median(mean_shifts),
            "median_pos_peak_z_diff": _finite_median(pos_peak_diffs),
            "cold_median_margin": float(np.median(cold_margins)),
            "after_speech_median_margin": _finite_median(ctx_margins),
        },
        "triggers": trigger_results,
        "differentiable_mel_optimization": mel_opt,
        "elapsed_s": round(time.perf_counter() - t0, 3),
    }
