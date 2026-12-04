"""Logit Lens, Jacobian Lens (J-Lens), and submodule causal attribution for Parakeet TDT."""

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
    synthesize_say,
)
from ane_weights.geometry import cosine_sim, effective_rank
from ane_weights.parakeet_ref import ParakeetMLX, _layer_norm, relative_positions_mlx
from ane_weights.types import BLANK_ID, D_MODEL, LAYERS, VOCAB, MagMode


def _logit_lens_metrics(logits_1d: np.ndarray, target_tok: int) -> tuple[float, int, float, float, float]:
    """Computes blank_prob, top_id, top_margin, target_margin, and vocab+blank entropy."""
    vocab_logits = logits_1d[:VOCAB]
    top_id = int(np.argmax(vocab_logits))
    blank_logit = float(logits_1d[BLANK_ID])
    all_v = logits_1d[: VOCAB + 1]
    shifted = all_v - float(np.max(all_v))
    probs = np.exp(shifted)
    probs /= np.sum(probs)
    entropy = float(-np.sum(probs * np.log(np.maximum(probs, 1e-12))))
    return (
        float(probs[BLANK_ID]),
        top_id,
        float(vocab_logits[top_id] - blank_logit),
        float(vocab_logits[target_tok] - blank_logit),
        entropy,
    )


def _select_calibration_clips(
    model: ParakeetMLX,
    wav_path: str | Path | None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Prepares a real speech clip and the strongest hallucination/trigger clip for J-Lens comparison."""
    if wav_path is not None:
        speech_audio = read_wav_f32(Path(wav_path))
    else:
        with tempfile.TemporaryDirectory() as tmpdir:
            speech_audio = synthesize_say("Okay, testing one two three.", Path(tmpdir) / "speech.wav")
    speech_res = model.transcribe(speech_audio, mag_mode=MagMode.L2)

    bank = build_acoustic_trigger_bank(seed=42)
    rng = np.random.default_rng(123)
    best_trig: dict[str, Any] | None = None
    best_score = -1e9
    for item in bank:
        cold_audio, _, _ = embed_in_cold_window(item["audio"], rng, window_s=0.80)
        res = model.transcribe(cold_audio, mag_mode=MagMode.L2)
        score = res["peak_margin"] + (10.0 if res["text"] else 0.0)
        if score > best_score:
            best_score = score
            best_trig = {"item": item, "audio": cold_audio, "res": res}
    assert best_trig is not None
    return (
        {"label": "speech", "audio": speech_audio, "res": speech_res},
        {"label": best_trig["item"]["name"], "audio": best_trig["audio"], "res": best_trig["res"]},
    )


def _run_jlens_on_clip(
    model: ParakeetMLX,
    clip_label: str,
    res: dict[str, Any],
    n_probes: int = 32,
) -> dict[str, Any]:
    """Computes Logit Lens, J-Lens exact readout pulls, J-Lens spectrum, and submodule attribution."""
    mel_mx = mx.array(res["mel"], dtype=mx.float32)
    enc_proj, states = model.encode_all(mel_mx, return_hidden=True)
    assert states is not None
    mx.eval(enc_proj, *states)
    t = enc_proj.shape[1]
    pos = relative_positions_mlx(t, model.dtype)
    pred_vec = model.initial_pred_vec()
    h23 = states[LAYERS]

    t_star = res["peak_frame"]
    target_tok = res["peak_nonblank_id"]
    target_piece = model.pieces[target_tok]

    # 1. Logit Lens (raw h_l and Normalized Logit Lens via L23.norm_out) across states [-1 .. 23]
    logit_lens_rows: list[dict[str, Any]] = []
    h23_star = np.array(h23[0, t_star], dtype=np.float32)
    l23_nw = model.layers[LAYERS - 1]["out_nw"]
    l23_nb = model.layers[LAYERS - 1]["out_nb"]
    for idx, st in enumerate(states):
        layer_id = idx - 1
        ll_logits = model.joint_logits(model.project_joint_enc(st), pred_vec)
        st_normed = _layer_norm(st, l23_nw, l23_nb) if idx < LAYERS else st
        nll_logits = model.joint_logits(model.project_joint_enc(st_normed), pred_vec)
        mx.eval(ll_logits, nll_logits)
        lg = np.array(ll_logits[0, t_star], dtype=np.float32)
        nlg = np.array(nll_logits[0, t_star], dtype=np.float32)
        blank_p, top_id, top_margin, target_margin, entropy = _logit_lens_metrics(lg, target_tok)
        nblank_p, ntop_id, ntop_margin, ntarget_margin, n_entropy = _logit_lens_metrics(nlg, target_tok)
        st_star = np.array(st[0, t_star], dtype=np.float32)
        logit_lens_rows.append(
            {
                "layer": layer_id,
                "blank_prob": blank_p,
                "top_nonblank_id": top_id,
                "top_nonblank_piece": model.pieces[top_id],
                "top_nonblank_margin": top_margin,
                "target_margin": target_margin,
                "vocab_entropy": entropy,
                "normed_blank_prob": nblank_p,
                "normed_top_nonblank_piece": model.pieces[ntop_id],
                "normed_top_nonblank_margin": ntop_margin,
                "normed_target_margin": ntarget_margin,
                "normed_vocab_entropy": n_entropy,
                "cos_to_h23": cosine_sim(st_star, h23_star),
                "norm_ratio_to_h23": float(np.linalg.norm(st_star) / max(float(np.linalg.norm(h23_star)), 1e-12)),
            }
        )

    # 2. Single-pass multi-layer J-Lens VJP setup: inject zero eps_l after each layer 0..23
    h_pre = states[0]
    zeros_layers = [mx.zeros_like(h_pre) for _ in range(LAYERS)]

    def forward_with_layer_eps(eps_list: list[mx.array]) -> mx.array:
        x = h_pre
        for l_idx in range(LAYERS):
            x, _, _, _, _ = model.forward_layer_deltas(l_idx, x, pos)
            x = x + eps_list[l_idx]
        return x

    def vjp_all_layers_margin(tok_id: int) -> list[np.ndarray]:
        def scalar_margin(eps_list: list[mx.array]) -> mx.array:
            h_final = forward_with_layer_eps(eps_list)
            lg = model.joint_logits(model.project_joint_enc(h_final), pred_vec)
            return lg[0, t_star, tok_id] - lg[0, t_star, BLANK_ID]

        _, grads = mx.value_and_grad(scalar_margin)(zeros_layers)
        mx.eval(*grads)
        return [np.array(g[0, t_star], dtype=np.float32) for g in grads]

    piece_idx = {p: i for i, p in enumerate(model.pieces)}
    readout_targets = {f"winning({target_piece})": target_tok}
    for rname in ("Okay", "Ye", "hm", "uh"):
        # Filler pieces are vocabulary-specific; read out only the ones this tokenizer has.
        if "\u2581" + rname in piece_idx:
            readout_targets[rname] = piece_idx["\u2581" + rname]
    jlens_readouts: dict[str, list[dict[str, float]]] = {}
    for rname, rtok in readout_targets.items():
        g_list = vjp_all_layers_margin(rtok)
        g_top = g_list[-1]
        g_top_norm = float(np.linalg.norm(g_top)) + 1e-12
        rows: list[dict[str, float]] = []
        for l_idx in range(LAYERS):
            g_l = g_list[l_idx]
            h_l = np.array(states[l_idx + 1][0, t_star], dtype=np.float32)
            rows.append(
                {
                    "layer": l_idx,
                    "grad_norm": float(np.linalg.norm(g_l)),
                    "jacobian_gain": float(np.linalg.norm(g_l) / g_top_norm),
                    "cos_to_g23": cosine_sim(g_l, g_top),
                    "jlens_dot": float(np.dot(g_l, h_l)),
                    "logit_lens_dot": float(np.dot(g_top, h_l)),
                }
            )
        jlens_readouts[rname] = rows

    # 3. Jacobian singular spectrum & effective rank of J_l(t*) across l = 0..23
    h_pre_batched = mx.broadcast_to(h_pre, (n_probes, t, D_MODEL))
    zeros_batched = [mx.zeros((n_probes, t, D_MODEL), dtype=model.dtype) for _ in range(LAYERS)]

    def forward_h23_batched(*eps_list: mx.array) -> tuple[mx.array]:
        x = h_pre_batched
        for l_idx in range(LAYERS):
            x, _, _, _, _ = model.forward_layer_deltas(l_idx, x, pos)
            x = x + eps_list[l_idx]
        return (x[:, t_star, :],)

    rng = np.random.default_rng(2026)
    omega = rng.standard_normal((n_probes, D_MODEL)).astype(np.float32)
    _, vjps = mx.vjp(forward_h23_batched, zeros_batched, [mx.array(omega, dtype=model.dtype)])
    mx.eval(*vjps)
    y_mats = [np.array(vjps[l_idx][:, t_star, :], dtype=np.float32).T for l_idx in range(LAYERS)]

    jacobian_spectrum: list[dict[str, Any]] = []
    for l_idx in range(LAYERS):
        y_l = y_mats[l_idx]
        hutch_frob_sq = float(np.mean(np.sum(y_l**2, axis=0)))
        if l_idx == LAYERS - 1:
            jacobian_spectrum.append(
                {
                    "layer": l_idx,
                    "sigma_1": 1.0,
                    "sigma_2": 1.0,
                    "sigma_10": 1.0,
                    "hutch_frobenius": math.sqrt(float(D_MODEL)),
                    "stable_rank_est": float(D_MODEL),
                    "effective_rank_top_k": float(n_probes),
                }
            )
            continue
        q_l, _ = np.linalg.qr(y_l.astype(np.float64))
        h_in_batched = mx.broadcast_to(states[l_idx + 1], (n_probes, t, D_MODEL))
        tan_np = np.zeros((n_probes, t, D_MODEL), dtype=np.float32)
        tan_np[:, t_star, :] = q_l.T.astype(np.float32)
        tangents = mx.array(tan_np, dtype=model.dtype)

        def _jvp_tail(z: mx.array, start: int = l_idx + 1) -> tuple[mx.array]:
            return (model.forward_from_layer(start, z, pos),)

        _, jvp_out = mx.jvp(_jvp_tail, [h_in_batched], [tangents])
        mx.eval(jvp_out[0])
        b_l = np.array(jvp_out[0][:, t_star, :], dtype=np.float64).T
        sv = np.linalg.svd(b_l, compute_uv=False)
        s1 = float(sv[0])
        jacobian_spectrum.append(
            {
                "layer": l_idx,
                "sigma_1": s1,
                "sigma_2": float(sv[1]) if len(sv) > 1 else 0.0,
                "sigma_10": float(sv[9]) if len(sv) > 9 else 0.0,
                "hutch_frobenius": math.sqrt(max(hutch_frob_sq, 0.0)),
                "stable_rank_est": hutch_frob_sq / max(s1**2, 1e-12),
                "effective_rank_top_k": effective_rank(sv),
            }
        )

    # 4. Submodule causal attribution g_{l,sub}^T Delta_sub^(l) on target margin at t*
    sub_deltas: list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = []
    cur_x = h_pre
    for l_idx in range(LAYERS):
        cur_x, d_ff1, d_mha, d_conv, d_ff2 = model.forward_layer_deltas(l_idx, cur_x, pos)
        mx.eval(cur_x, d_ff1, d_mha, d_conv, d_ff2)
        sub_deltas.append(
            (
                np.array(d_ff1[0, t_star], dtype=np.float32),
                np.array(d_mha[0, t_star], dtype=np.float32),
                np.array(d_conv[0, t_star], dtype=np.float32),
                np.array(d_ff2[0, t_star], dtype=np.float32),
            )
        )

    zeros_sub = [
        (mx.zeros_like(h_pre), mx.zeros_like(h_pre), mx.zeros_like(h_pre), mx.zeros_like(h_pre))
        for _ in range(LAYERS)
    ]

    def sub_margin(sub_eps_list: list[tuple[mx.array, mx.array, mx.array, mx.array]]) -> mx.array:
        x = h_pre
        for l_idx in range(LAYERS):
            x = model.forward_layer_with_sub_eps(l_idx, x, pos, sub_eps_list[l_idx])
        lg = model.joint_logits(model.project_joint_enc(x), pred_vec)
        return lg[0, t_star, target_tok] - lg[0, t_star, BLANK_ID]

    margin_val, sub_grads = mx.value_and_grad(sub_margin)(zeros_sub)
    flat_grads = [g for tup in sub_grads for g in tup]
    mx.eval(margin_val, *flat_grads)

    sub_names = ("FF1", "MHA", "Conv", "FF2")
    attribution_rows: list[dict[str, Any]] = []
    sub_totals = {sn: 0.0 for sn in sub_names}
    for l_idx in range(LAYERS):
        row: dict[str, Any] = {"layer": l_idx}
        for s_i, sn in enumerate(sub_names):
            g_np = np.array(sub_grads[l_idx][s_i][0, t_star], dtype=np.float32)
            d_np = sub_deltas[l_idx][s_i]
            val = float(np.dot(g_np, d_np))
            row[sn] = val
            sub_totals[sn] += val
        row["layer_total"] = sum(row[sn] for sn in sub_names)
        attribution_rows.append(row)

    return {
        "clip_label": clip_label,
        "transcribed_text": res["text"],
        "target_frame": t_star,
        "enc_frames": t,
        "target_token": {"id": target_tok, "piece": target_piece, "margin": res["peak_margin"]},
        "logit_lens": logit_lens_rows,
        "jlens_readouts": jlens_readouts,
        "jacobian_spectrum": jacobian_spectrum,
        "submodule_attribution": {
            "per_layer": attribution_rows,
            "totals_by_submodule": sub_totals,
        },
    }


def run_jlens(
    model_dir: str | Path,
    wav_path: str | Path | None = None,
    n_probes: int = 32,
) -> dict[str, Any]:
    """Runs Logit Lens, Jacobian Lens, and submodule causal attribution on speech vs strongest trigger."""
    t0 = time.perf_counter()
    model = ParakeetMLX(Path(model_dir), dtype=mx.float32)
    speech_clip, trig_clip = _select_calibration_clips(model, wav_path)
    speech_out = _run_jlens_on_clip(model, speech_clip["label"], speech_clip["res"], n_probes=n_probes)
    trig_out = _run_jlens_on_clip(model, trig_clip["label"], trig_clip["res"], n_probes=n_probes)
    return {
        "n_probes": n_probes,
        "speech": speech_out,
        "trigger": trig_out,
        "elapsed_s": round(time.perf_counter() - t0, 3),
    }
