"""Checkpoint tensor diffing and end-to-end functional verification."""

from __future__ import annotations

import math
import tempfile
from pathlib import Path
from typing import Any

import numpy as np

from ane_weights.audio import (
    build_acoustic_trigger_bank,
    compute_mel,
    embed_in_cold_window,
    read_wav_f32,
    synthesize_say,
)
from ane_weights.geometry import ane_q8_row_rel_l2, cosine_sim, pre_ln_analytical_bound, quantize_row_sym_int8
from ane_weights.parakeet_ref import ParakeetMLX
from ane_weights.policy import (
    Q8_OUTLIER_REL_L2,
    ane_linear_mul_scale,
    discover_encoder_layer_indices,
    encoder_layer_prefix,
    is_fastconformer_linear_weight,
)
from ane_weights.safetensors_io import (
    detokenize_words,
    join_words,
    load_safetensors_numpy,
    resolve_safetensors_path,
    sha256_file,
)
from ane_weights.types import (
    BLANK_ID,
    D_MODEL,
    KERNEL,
    NORM_EPS,
    VOCAB,
    MagMode,
    TensorDiff,
    VerificationReport,
)


def _max_abs_diff(a: np.ndarray, b: np.ndarray) -> float:
    """max|b - a|, or +inf when the arrays differ at a non-finite entry.

    NaN compares false against everything, so max() and `> tol` checks silently drop it; a NaN or Inf that
    appears (or changes) on one side must count as an unbounded difference, never as "no difference".
    """
    if a.size == 0:
        return 0.0
    a64 = a.astype(np.float64, copy=False)
    b64 = b.astype(np.float64, copy=False)
    with np.errstate(invalid="ignore", over="ignore"):
        diff = np.abs(b64 - a64)
    if np.all(np.isfinite(diff)):
        return float(np.max(diff))
    same = (a64 == b64) | (np.isnan(a64) & np.isnan(b64))
    return float(np.max(diff[np.isfinite(diff)], initial=0.0)) if bool(np.all(same | np.isfinite(diff))) else math.inf


def _collect_dw_conv_stats(w_a: dict[str, np.ndarray], w_b: dict[str, np.ndarray]) -> dict[str, Any]:
    """Computes raw and BN-folded depthwise conv max-abs stats across present encoder layers."""
    layers_out: list[dict[str, Any]] = []
    max_before = 0.0
    max_after = 0.0

    for i in discover_encoder_layer_indices(w_a):
        p = encoder_layer_prefix(i)
        dw_key = p + "conv.depthwise_conv.weight"
        if dw_key not in w_a or dw_key not in w_b:
            continue
        dw_a = w_a[dw_key].astype(np.float64)
        dw_b = w_b[dw_key].astype(np.float64)
        raw_a = float(np.max(np.abs(dw_a)))
        raw_b = float(np.max(np.abs(dw_b)))

        entry: dict[str, Any] = {
            "layer": i,
            "raw_max_abs_before": raw_a,
            "raw_max_abs_after": raw_b,
        }
        bn_keys = (
            p + "conv.batch_norm.weight",
            p + "conv.batch_norm.bias",
            p + "conv.batch_norm.running_mean",
            p + "conv.batch_norm.running_var",
        )
        if all(bk in w_a and bk in w_b for bk in bn_keys):
            for tag, w_dict in (("before", w_a), ("after", w_b)):
                gamma = w_dict[bn_keys[0]].astype(np.float64)
                var = w_dict[bn_keys[3]].astype(np.float64)
                scale = gamma / np.sqrt(var + NORM_EPS)
                dw_mat = w_dict[dw_key].reshape(D_MODEL, KERNEL).astype(np.float64) * scale[:, None]
                folded_max = float(np.max(np.abs(dw_mat)))
                entry[f"folded_max_abs_{tag}"] = folded_max
                entry[f"folded_l1_row_max_{tag}"] = float(np.max(np.sum(np.abs(dw_mat), axis=1)))
                entry[f"bn_scale_abs_max_{tag}"] = float(np.max(np.abs(scale)))
            max_before = max(max_before, float(entry["folded_max_abs_before"]))
            max_after = max(max_after, float(entry["folded_max_abs_after"]))
        else:
            max_before = max(max_before, raw_a)
            max_after = max(max_after, raw_b)
        layers_out.append(entry)

    return {
        "layers": layers_out,
        "max_abs_before": max_before,
        "max_abs_after": max_after,
    }


def _collect_pre_ln_stats(w_a: dict[str, np.ndarray], w_b: dict[str, np.ndarray]) -> dict[str, Any]:
    """Computes Cauchy-Schwarz pre-LayerNorm worst-case output bounds before and after."""
    layers_out: list[dict[str, Any]] = []
    max_bound_before = 0.0
    max_bound_after = 0.0

    for i in discover_encoder_layer_indices(w_a):
        p = encoder_layer_prefix(i)
        layer_entry: dict[str, Any] = {"layer": i}
        pairs: list[tuple[str, str, tuple[str, ...]]] = [
            ("ff1_linear1", p + "norm_feed_forward1", (p + "feed_forward1.linear1.weight",)),
            (
                "mha_qkv",
                p + "norm_self_att",
                (
                    p + "self_attn.linear_q.weight",
                    p + "self_attn.linear_k.weight",
                    p + "self_attn.linear_v.weight",
                ),
            ),
            ("conv_pw1", p + "norm_conv", (p + "conv.pointwise_conv1.weight",)),
            ("ff2_linear1", p + "norm_feed_forward2", (p + "feed_forward2.linear1.weight",)),
        ]
        for label, ln_prefix, mat_keys in pairs:
            nw, nb = ln_prefix + ".weight", ln_prefix + ".bias"
            needed = (*mat_keys, nw, nb)
            if not all(k in w_a and k in w_b for k in needed):
                continue
            mat_a = np.concatenate([w_a[k] for k in mat_keys], axis=0) if len(mat_keys) > 1 else w_a[mat_keys[0]]
            mat_b = np.concatenate([w_b[k] for k in mat_keys], axis=0) if len(mat_keys) > 1 else w_b[mat_keys[0]]
            b_a = pre_ln_analytical_bound(mat_a, w_a[nw], w_a[nb])
            b_b = pre_ln_analytical_bound(mat_b, w_b[nw], w_b[nb])
            layer_entry[label] = {
                "max_bound_before": b_a["max_bound"],
                "max_bound_after": b_b["max_bound"],
            }
            max_bound_before = max(max_bound_before, float(b_a["max_bound"]))
            max_bound_after = max(max_bound_after, float(b_b["max_bound"]))

        if len(layer_entry) > 1:
            layers_out.append(layer_entry)

    return {
        "layers": layers_out,
        "max_bound_before": max_bound_before,
        "max_bound_after": max_bound_after,
    }


def diff_checkpoints(path_a: str | Path, path_b: str | Path) -> dict[str, Any]:
    """Compares two safetensors checkpoints tensor-by-tensor plus Q8 outlier, dw_conv, and pre-LN stats."""
    st_a = resolve_safetensors_path(path_a)
    st_b = resolve_safetensors_path(path_b)
    sha_a = sha256_file(st_a)
    sha_b = sha256_file(st_b)
    w_a = load_safetensors_numpy(st_a)
    w_b = load_safetensors_numpy(st_b)

    keys_a = set(w_a)
    keys_b = set(w_b)
    only_in_a = sorted(keys_a - keys_b)
    only_in_b = sorted(keys_b - keys_a)
    common_keys = sorted(keys_a & keys_b)

    all_diffs: list[TensorDiff] = []
    changed_diffs: list[TensorDiff] = []
    shape_mismatches: list[dict[str, Any]] = []
    overall_max_abs = 0.0
    total_diff_sq = 0.0
    total_base_sq = 0.0

    for k in common_keys:
        arr_a = w_a[k]
        arr_b = w_b[k]
        if arr_a.shape != arr_b.shape:
            shape_mismatches.append({"name": k, "shape_a": list(arr_a.shape), "shape_b": list(arr_b.shape)})
            td = TensorDiff(
                name=k,
                shape=tuple(arr_a.shape),
                max_abs_diff=float("inf"),
                rel_l2_diff=float("inf"),
            )
            all_diffs.append(td)
            changed_diffs.append(td)
            continue

        a64 = arr_a.astype(np.float64)
        b64 = arr_b.astype(np.float64)
        max_abs = _max_abs_diff(a64, b64)
        if math.isfinite(max_abs):
            # Entries that are the same NaN/Inf on both sides carry no difference and no usable base energy.
            both_fin = np.isfinite(a64) & np.isfinite(b64)
            diff = np.where(both_fin, b64 - a64, 0.0)
            diff_sq = float(np.sum(diff * diff))
            base_sq = float(np.sum(np.where(both_fin, a64 * a64, 0.0)))
            rel_l2 = math.sqrt(diff_sq / base_sq) if base_sq > 0.0 else (0.0 if max_abs == 0.0 else math.inf)
        else:
            diff_sq = math.inf
            base_sq = 0.0
            rel_l2 = math.inf
        total_diff_sq += diff_sq
        total_base_sq += base_sq
        overall_max_abs = max(overall_max_abs, max_abs)

        q8_before: float | None = None
        q8_after: float | None = None
        if arr_a.ndim >= 2:
            q8_before = float(quantize_row_sym_int8(arr_a)[3])
            q8_after = float(quantize_row_sym_int8(arr_b)[3])

        td = TensorDiff(
            name=k,
            shape=tuple(arr_a.shape),
            max_abs_diff=max_abs,
            rel_l2_diff=rel_l2,
            q8_rel_l2_before=q8_before,
            q8_rel_l2_after=q8_after,
        )
        all_diffs.append(td)
        if max_abs > 0.0:
            changed_diffs.append(td)

    fc_keys = [k for k in common_keys if is_fastconformer_linear_weight(k) and w_a[k].shape == w_b[k].shape]
    q8_keys = fc_keys if fc_keys else [
        k for k in common_keys if w_a[k].ndim >= 2 and w_a[k].shape == w_b[k].shape and min(w_a[k].shape) > 1
    ]

    q8_mats_before = 0
    q8_mats_after = 0
    q8_rows_before = 0
    q8_rows_after = 0
    for k in q8_keys:
        mul_scale = ane_linear_mul_scale(k)
        ra = ane_q8_row_rel_l2(w_a[k], mul_scale)
        rb = ane_q8_row_rel_l2(w_b[k], mul_scale)
        ca = int(np.sum(ra > Q8_OUTLIER_REL_L2))
        cb = int(np.sum(rb > Q8_OUTLIER_REL_L2))
        q8_rows_before += ca
        q8_rows_after += cb
        if ca > 0:
            q8_mats_before += 1
        if cb > 0:
            q8_mats_after += 1

    if math.isinf(total_diff_sq):
        overall_rel_l2 = math.inf
    else:
        overall_rel_l2 = math.sqrt(total_diff_sq / max(total_base_sq, 1e-24)) if total_diff_sq > 0.0 else 0.0

    return {
        "path_a": str(st_a),
        "path_b": str(st_b),
        "sha256_a": sha_a,
        "sha256_b": sha_b,
        "only_in_a": only_in_a,
        "only_in_b": only_in_b,
        "shape_mismatches": shape_mismatches,
        "total_tensors": len(common_keys),
        "changed_count": len(changed_diffs),
        "unchanged_count": len(common_keys) - len(changed_diffs),
        "max_abs_diff": overall_max_abs,
        "rel_l2_diff": overall_rel_l2,
        "q8_scanned_matrices": len(q8_keys),
        "q8_outlier_matrices_before": q8_mats_before,
        "q8_outlier_matrices_after": q8_mats_after,
        "q8_outlier_rows_before": q8_rows_before,
        "q8_outlier_rows_after": q8_rows_after,
        "dw_conv": _collect_dw_conv_stats(w_a, w_b),
        "pre_ln": _collect_pre_ln_stats(w_a, w_b),
        "changed_tensors": [td.to_dict() for td in changed_diffs],
        "tensors": [td.to_dict() for td in all_diffs],
    }


def _eval_model_clip(model: ParakeetMLX, samples: np.ndarray) -> dict[str, Any]:
    """Runs single-pass encode_all(return_hidden=True) + greedy decode on one audio clip."""
    import mlx.core as mx

    mel_np, _ = compute_mel(samples, mag_mode=MagMode.L2)
    mel_mx = mx.array(mel_np, dtype=mx.float32)
    enc_proj, states = model.encode_all(mel_mx, return_hidden=True)
    assert states is not None
    mx.eval(enc_proj, states[-1])
    tokens, init_logits = model.decode_greedy(enc_proj)
    text = join_words(detokenize_words(model.pieces, tokens))
    vocab_logits = init_logits[:, :VOCAB]
    blank_logits = init_logits[:, BLANK_ID]
    blank_margins = blank_logits - np.max(vocab_logits, axis=-1)
    return {
        "text": text,
        "tokens": tokens,
        "h23": np.array(states[-1][0], dtype=np.float32),
        "enc_proj": np.array(enc_proj[0], dtype=np.float32),
        "init_logits": init_logits,
        "min_blank_margin": float(np.min(blank_margins)),
    }


def _load_speech_clips(wav_paths: list[str | Path] | None) -> list[tuple[str, np.ndarray]]:
    """Loads caller WAVs or synthesizes default macOS speech verification sentences."""
    if wav_paths:
        return [(Path(p).name, read_wav_f32(Path(p))) for p in wav_paths]
    sentences = (
        ("say_1", "The quick brown fox jumps over the lazy dog."),
        ("say_2", "Weight space programming reveals Jacobian structure across conformer layers."),
        ("say_3", "Please verify that speech recognition remains accurate after editing."),
    )
    with tempfile.TemporaryDirectory() as tmpdir:
        tmp = Path(tmpdir)
        return [(name, synthesize_say(txt, tmp / f"{name}.wav")) for name, txt in sentences]


def verify_checkpoints(
    src_dir: str | Path,
    cand_dir: str | Path,
    wav_paths: list[str | Path] | None = None,
    max_logit_tol: float | None = None,
) -> VerificationReport:
    """Evaluates speech exact match, encoder cosine sim, logit delta, and trigger hallucinations."""
    import mlx.core as mx

    src_model = ParakeetMLX.from_dir(Path(src_dir), dtype=mx.float32)
    cand_model = ParakeetMLX.from_dir(Path(cand_dir), dtype=mx.float32)

    speech_clips = _load_speech_clips(wav_paths)
    bank = build_acoustic_trigger_bank(seed=42)
    rng = np.random.default_rng(123)
    trigger_clips = [
        (item["name"], item["category"], embed_in_cold_window(item["audio"], rng, window_s=0.80)[0])
        for item in bank
    ]

    clip_records: list[dict[str, Any]] = []
    speech_matches = 0
    h23_sims: list[float] = []
    max_speech_logit_diff = 0.0

    for label, audio in speech_clips:
        s_res = _eval_model_clip(src_model, audio)
        c_res = _eval_model_clip(cand_model, audio)
        exact = c_res["text"] == s_res["text"]
        if exact:
            speech_matches += 1
        h23_cos = cosine_sim(s_res["h23"], c_res["h23"])
        enc_cos = cosine_sim(s_res["enc_proj"], c_res["enc_proj"])
        logit_diff = _max_abs_diff(s_res["init_logits"], c_res["init_logits"])
        h23_sims.append(h23_cos)
        max_speech_logit_diff = max(max_speech_logit_diff, logit_diff)
        clip_records.append(
            {
                "kind": "speech",
                "name": label,
                "exact_match": exact,
                "text_before": s_res["text"],
                "text_after": c_res["text"],
                "h23_cos_sim": h23_cos,
                "enc_proj_cos_sim": enc_cos,
                "max_abs_logit_diff": logit_diff,
            }
        )

    halluc_tokens_before = 0
    halluc_tokens_after = 0
    margin_deltas: list[float] = []
    all_triggers_finite = True

    for name, category, audio in trigger_clips:
        s_res = _eval_model_clip(src_model, audio)
        c_res = _eval_model_clip(cand_model, audio)
        n_before = len(s_res["tokens"])
        n_after = len(c_res["tokens"])
        halluc_tokens_before += n_before
        halluc_tokens_after += n_after
        bm_delta = c_res["min_blank_margin"] - s_res["min_blank_margin"]
        margin_deltas.append(bm_delta)
        trig_logit_diff = _max_abs_diff(s_res["init_logits"], c_res["init_logits"])
        if not (math.isfinite(trig_logit_diff) and math.isfinite(c_res["min_blank_margin"])):
            all_triggers_finite = False
        clip_records.append(
            {
                "kind": "nonspeech_trigger",
                "name": name,
                "category": category,
                "tokens_before": n_before,
                "tokens_after": n_after,
                "text_before": s_res["text"],
                "text_after": c_res["text"],
                "blank_margin_before": s_res["min_blank_margin"],
                "blank_margin_after": c_res["min_blank_margin"],
                "blank_margin_delta": bm_delta,
                "max_abs_logit_diff": trig_logit_diff,
            }
        )

    speech_exact_rate = speech_matches / len(speech_clips) if speech_clips else 1.0
    mean_h23_cos = float(np.mean(h23_sims)) if h23_sims else 1.0
    blank_margin_delta = float(np.mean(margin_deltas)) if margin_deltas else 0.0
    tol_ok = True if max_logit_tol is None else (max_speech_logit_diff <= max_logit_tol)
    # A candidate that emits NaN/Inf logits on speech or trigger clips fails outright, with or without a tolerance.
    passed = bool(
        speech_exact_rate >= 1.0
        and tol_ok
        and math.isfinite(max_speech_logit_diff)
        and all_triggers_finite
    )

    return VerificationReport(
        passed=passed,
        speech_exact_match_rate=speech_exact_rate,
        encoder_mean_cos_sim=mean_h23_cos,
        max_abs_logit_diff=max_speech_logit_diff,
        nonspeech_hallucinations_before=halluc_tokens_before,
        nonspeech_hallucinations_after=halluc_tokens_after,
        blank_margin_delta=blank_margin_delta,
        clips=tuple(clip_records),
    )


__all__ = [
    "diff_checkpoints",
    "verify_checkpoints",
]
