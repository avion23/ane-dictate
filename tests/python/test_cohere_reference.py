"""Exhaustive math-law, analytical VJP, overlay equivalence, and real-model parity tests for `cohere.reference`."""

from __future__ import annotations

import math
import wave
from pathlib import Path

import numpy as np
import pytest

from ane_weights.cohere.reference import (
    CohereReferenceModel,
    CohereTokenizer,
    DecoderForwardTrace,
    EncoderTrace,
    WeightOverlay,
    apply_rope_1d_vjp,
    rmsnorm_vjp,
)
from ane_weights.cohere.spec import CohereConfig, PromptSpec, TranscriptMode

_REPO_ROOT = Path(__file__).resolve().parents[2]
_SAMPLE_EN_WAV = _REPO_ROOT / "tests" / "fixtures" / "sample_en.wav"
_COHERE_NANO_DIR = Path.home() / "Library" / "Application Support" / "ane-dictate" / "cohere-nano"
_EXPECTED_SAMPLE_EN = "Mr. Quilter is the apostle of the middle classes, and we are glad to welcome his gospel."


def _make_synthetic_vocab() -> list[str]:
    return [
        "<unk>",
        "<|nospeech|>",
        "<pad>",
        "<|endoftext|>",
        "<|startoftranscript|>",
        "<|pnc|>",
        "<|nopnc|>",
        "<|startofcontext|>",
        "<|clean|>",
        "<|verbatim|>",
        "<|unklang|>",
        "<|en|>",
        "<|fr|>",
        "\u2581",
        "\u2581hello",
        "\u2581world",
        "!",
        "<0xC3>",
        "<0xA9>",
        "\u2581caf",
        "\u2581test",
        "\u2581one",
        "\u2581two",
        "\u2581three",
    ]


def _make_synthetic_cfg(*, dec_vocab: int = 24, ctc_vocab: int = 12) -> CohereConfig:
    return CohereConfig(
        enc_hidden=16,
        enc_layers=2,
        enc_heads=2,
        enc_ffn=32,
        conv_kernel=5,
        subsampling_factor=8,
        subsampling_channels=8,
        mel_bins=16,
        ffn_residual_scale=0.5,
        rms_norm_eps=1e-6,
        rope_theta=10000.0,
        dec_vocab=dec_vocab,
        dec_hidden=16,
        dec_layers=3,
        dec_q_heads=4,
        dec_kv_heads=2,
        dec_head_dim=4,
        dec_ffn=24,
        ctc_layer=1,
        ctc_vocab=ctc_vocab,
        wb_layer=2,
        wb_hidden=8,
        wb_kernel=3,
        wb_dilations=(1, 2),
        residual_stream_scale=64.0,
    )


def _make_synthetic_weights(cfg: CohereConfig, seed: int = 20261215) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(seed)

    def mat(shape: tuple[int, ...], scale: float = 0.25) -> np.ndarray:
        return (rng.normal(size=shape) * scale).astype(np.float64)

    def ones_perturbed(shape: tuple[int, ...], scale: float = 0.15) -> np.ndarray:
        return (1.0 + rng.normal(size=shape) * scale).astype(np.float64)

    w: dict[str, np.ndarray] = {}
    # Mel frontend
    fb = np.abs(rng.normal(size=(1, cfg.mel_bins, 257))).astype(np.float64) * 0.05
    win = np.hanning(400).astype(np.float64)
    w["preprocessor.featurizer.fb"] = fb
    w["preprocessor.featurizer.window"] = win

    # 8x Conv2D subsampler
    sc = cfg.subsampling_channels
    w["encoder.pre_encode.conv.0.weight"] = mat((sc, 1, 3, 3))
    w["encoder.pre_encode.conv.0.bias"] = mat((sc,), 0.05)
    w["encoder.pre_encode.conv.2.weight"] = mat((sc, 1, 3, 3))
    w["encoder.pre_encode.conv.2.bias"] = mat((sc,), 0.05)
    w["encoder.pre_encode.conv.3.weight"] = mat((sc, sc, 1, 1))
    w["encoder.pre_encode.conv.3.bias"] = mat((sc,), 0.05)
    w["encoder.pre_encode.conv.5.weight"] = mat((sc, 1, 3, 3))
    w["encoder.pre_encode.conv.5.bias"] = mat((sc,), 0.05)
    w["encoder.pre_encode.conv.6.weight"] = mat((sc, sc, 1, 1))
    w["encoder.pre_encode.conv.6.bias"] = mat((sc,), 0.05)
    sub_freq = cfg.mel_bins // cfg.subsampling_factor
    w["encoder.pre_encode.out.weight"] = mat((cfg.enc_hidden, sc * sub_freq))
    w["encoder.pre_encode.out.bias"] = mat((cfg.enc_hidden,), 0.05)

    # Encoder layers
    eh, ef, ehd = cfg.enc_hidden, cfg.enc_ffn, cfg.enc_head_dim
    for l_idx in range(cfg.enc_layers):
        p = f"encoder.layers.{l_idx}."
        for ff in ("feed_forward1", "feed_forward2"):
            w[p + f"norm_{ff}.weight"] = ones_perturbed((eh,))
            w[p + f"{ff}.gate_proj.weight"] = mat((ef, eh))
            w[p + f"{ff}.gate_proj.bias"] = mat((ef,), 0.05)
            w[p + f"{ff}.up_proj.weight"] = mat((ef, eh))
            w[p + f"{ff}.up_proj.bias"] = mat((ef,), 0.05)
            w[p + f"{ff}.down_proj.weight"] = mat((eh, ef))
            w[p + f"{ff}.down_proj.bias"] = mat((eh,), 0.05)
        w[p + "norm_self_att.weight"] = ones_perturbed((eh,))
        w[p + "self_attn.linear_q.weight"] = mat((eh, eh))
        w[p + "self_attn.linear_k.weight"] = mat((eh, eh))
        w[p + "self_attn.linear_v.weight"] = mat((eh, eh))
        w[p + "self_attn.q_norm.weight"] = ones_perturbed((ehd,))
        w[p + "self_attn.k_norm.weight"] = ones_perturbed((ehd,))
        w[p + "self_attn.linear_out.weight"] = mat((eh, eh))
        w[p + "self_attn.linear_out.bias"] = mat((eh,), 0.05)
        w[p + "norm_conv.weight"] = ones_perturbed((eh,))
        w[p + "conv.pointwise_conv1.weight"] = mat((2 * eh, eh, 1))
        w[p + "conv.pointwise_conv1.bias"] = mat((2 * eh,), 0.05)
        w[p + "conv.depthwise_conv.weight"] = mat((eh, 1, cfg.conv_kernel))
        w[p + "conv.depthwise_conv.bias"] = mat((eh,), 0.05)
        w[p + "conv.batch_norm.weight"] = ones_perturbed((eh,))
        w[p + "conv.batch_norm.bias"] = mat((eh,), 0.05)
        w[p + "conv.batch_norm.running_mean"] = mat((eh,), 0.05)
        w[p + "conv.batch_norm.running_var"] = np.abs(rng.normal(size=(eh,))) + 0.5
        w[p + "conv.pointwise_conv2.weight"] = mat((eh, eh, 1))
        w[p + "conv.pointwise_conv2.bias"] = mat((eh,), 0.05)
    w["encoder.final_norm.weight"] = ones_perturbed((eh,))

    # Aux CTC + Word boundary head
    w[f"aux_ctc.heads.{cfg.ctc_layer}.net.1.weight"] = mat((cfg.ctc_vocab, eh, 1))
    w[f"aux_ctc.heads.{cfg.ctc_layer}.net.1.bias"] = mat((cfg.ctc_vocab,), 0.05)
    bp = "aux_ctc.boundary_head."
    w[bp + "enc_proj.weight"] = mat((cfg.wb_hidden, eh))
    w[bp + "enc_proj.bias"] = mat((cfg.wb_hidden,), 0.05)
    w[bp + "mel_proj.weight"] = mat((cfg.wb_hidden, cfg.mel_bins, cfg.wb_kernel))
    w[bp + "mel_proj.bias"] = mat((cfg.wb_hidden,), 0.05)
    w[bp + "sub"] = mat((cfg.subsampling_factor, cfg.wb_hidden))
    for bi in range(len(cfg.wb_dilations)):
        w[f"{bp}blocks.{bi}.conv.weight"] = mat((cfg.wb_hidden, cfg.wb_hidden, cfg.wb_kernel))
        w[f"{bp}blocks.{bi}.conv.bias"] = mat((cfg.wb_hidden,), 0.05)
        w[f"{bp}blocks.{bi}.norm.weight"] = ones_perturbed((cfg.wb_hidden,))
        w[f"{bp}blocks.{bi}.norm.bias"] = mat((cfg.wb_hidden,), 0.05)
        w[f"{bp}blocks.{bi}.pw.weight"] = mat((cfg.wb_hidden, cfg.wb_hidden, 1))
        w[f"{bp}blocks.{bi}.pw.bias"] = mat((cfg.wb_hidden,), 0.05)
    w[bp + "out.weight"] = mat((2, cfg.wb_hidden, 1))
    w[bp + "out.bias"] = mat((2,), 0.05)

    # Decoder
    dh, df = cfg.dec_hidden, cfg.dec_ffn
    q_dim = cfg.dec_q_heads * cfg.dec_head_dim
    kv_dim = cfg.dec_kv_heads * cfg.dec_head_dim
    dhd = cfg.dec_head_dim
    p_dec = "transf_decoder._decoder."
    w[p_dec + "encoder_bridge.weight"] = mat((dh, eh))
    w[p_dec + "embedding.token_embedding.weight"] = mat((cfg.dec_vocab, dh), 0.5)
    w[p_dec + "final_norm.weight"] = ones_perturbed((dh,))
    for l_idx in range(cfg.dec_layers):
        lp = f"{p_dec}layers.{l_idx}."
        w[lp + "self_norm.weight"] = ones_perturbed((dh,))
        w[lp + "self_attention.q_proj.weight"] = mat((q_dim, dh))
        w[lp + "self_attention.k_proj.weight"] = mat((kv_dim, dh))
        w[lp + "self_attention.v_proj.weight"] = mat((kv_dim, dh))
        w[lp + "self_attention.q_norm.weight"] = ones_perturbed((dhd,))
        w[lp + "self_attention.k_norm.weight"] = ones_perturbed((dhd,))
        w[lp + "self_attention.o_proj.weight"] = mat((dh, q_dim))
        w[lp + "cross_norm.weight"] = ones_perturbed((dh,))
        w[lp + "cross_attention.q_proj.weight"] = mat((q_dim, dh))
        w[lp + "cross_attention.k_proj.weight"] = mat((q_dim, dh))
        w[lp + "cross_attention.v_proj.weight"] = mat((q_dim, dh))
        w[lp + "cross_attention.q_norm.weight"] = ones_perturbed((dhd,))
        w[lp + "cross_attention.k_norm.weight"] = ones_perturbed((dhd,))
        w[lp + "cross_attention.o_proj.weight"] = mat((dh, q_dim))
        w[lp + "ffn_norm.weight"] = ones_perturbed((dh,))
        w[lp + "ffn.gate_proj.weight"] = mat((df, dh))
        w[lp + "ffn.up_proj.weight"] = mat((df, dh))
        w[lp + "ffn.down_proj.weight"] = mat((dh, df))
    return w


def _make_synthetic_model(seed: int = 20261215) -> CohereReferenceModel:
    vocab = _make_synthetic_vocab()
    ctc_vocab = [f"\u2581c{i}" for i in range(11)] + ["<blank>"]
    tok = CohereTokenizer.from_vocab(vocab, ctc_id_to_piece=ctc_vocab)
    cfg = _make_synthetic_cfg(dec_vocab=len(vocab), ctc_vocab=len(ctc_vocab))
    weights = _make_synthetic_weights(cfg, seed=seed)
    return CohereReferenceModel.from_synthetic(cfg, weights, tok, compute_dtype=np.float64)


def _forward_decoder_from_layer(
    model: CohereReferenceModel,
    start_layer: int,
    h_in: np.ndarray,
    enc_bridged: np.ndarray,
    *,
    overlay: WeightOverlay | None = None,
) -> np.ndarray:
    """Pure FP64 helper running decoder layers `start_layer .. L_dec - 1` from an arbitrary `h_l`."""
    cfg = model.cfg
    h = np.array(h_in, dtype=np.float64, copy=True)
    enc = np.asarray(enc_bridged, dtype=np.float64)
    t_dec = h.shape[0]
    t_enc = enc.shape[0]
    h_q, h_kv, hd = cfg.dec_q_heads, cfg.dec_kv_heads, cfg.dec_head_dim
    gqa = h_q // h_kv
    inv_sqrt_hd = 1.0 / math.sqrt(hd)
    causal_mask = np.triu(np.full((t_dec, t_dec), -np.inf, dtype=np.float64), k=1)

    def rms64(x: np.ndarray, w: np.ndarray) -> np.ndarray:
        ms = np.mean(x * x, axis=-1, keepdims=True)
        return x / np.sqrt(ms + cfg.rms_norm_eps) * w

    def rope64(x: np.ndarray) -> np.ndarray:
        half = hd // 2
        inv_freq = cfg.rope_theta ** (-np.arange(0, hd, 2, dtype=np.float64) / float(hd))
        angles = np.arange(t_dec, dtype=np.float64)[:, None] * inv_freq[None, :]
        c, s = np.cos(angles), np.sin(angles)
        return np.concatenate([x[..., :half] * c - x[..., half:] * s, x[..., half:] * c + x[..., :half] * s], axis=-1)

    def sm64(s: np.ndarray) -> np.ndarray:
        m = np.max(s, axis=-1, keepdims=True)
        e = np.exp(s - np.where(np.isfinite(m), m, 0.0))
        return e / np.sum(e, axis=-1, keepdims=True)

    for l_idx in range(start_layer, cfg.dec_layers):
        lp = f"transf_decoder._decoder.layers.{l_idx}."
        # Self-attn
        xs = rms64(h, model.get_weight(lp + "self_norm.weight", overlay=overlay))
        w_sq = model.get_weight(lp + "self_attention.q_proj.weight", overlay=overlay)
        w_sk = model.get_weight(lp + "self_attention.k_proj.weight", overlay=overlay)
        w_sv = model.get_weight(lp + "self_attention.v_proj.weight", overlay=overlay)
        q = (xs @ w_sq.T).reshape(t_dec, h_q, hd).transpose(1, 0, 2)
        k = (xs @ w_sk.T).reshape(t_dec, h_kv, hd).transpose(1, 0, 2)
        v = (xs @ w_sv.T).reshape(t_dec, h_kv, hd).transpose(1, 0, 2)
        q = rope64(rms64(q, model.get_weight(lp + "self_attention.q_norm.weight", overlay=overlay)))
        k = rope64(rms64(k, model.get_weight(lp + "self_attention.k_norm.weight", overlay=overlay)))
        p_s = sm64((q * inv_sqrt_hd) @ np.repeat(k, gqa, axis=0).transpose(0, 2, 1) + causal_mask[None, :, :])
        ctx_s = (p_s @ np.repeat(v, gqa, axis=0)).transpose(1, 0, 2).reshape(t_dec, cfg.dec_hidden)
        h = h + ctx_s @ model.get_weight(lp + "self_attention.o_proj.weight", overlay=overlay).T
        # Cross-attn
        xc = rms64(h, model.get_weight(lp + "cross_norm.weight", overlay=overlay))
        w_cq = model.get_weight(lp + "cross_attention.q_proj.weight", overlay=overlay)
        w_ck = model.get_weight(lp + "cross_attention.k_proj.weight", overlay=overlay)
        w_cv = model.get_weight(lp + "cross_attention.v_proj.weight", overlay=overlay)
        cq = (xc @ w_cq.T).reshape(t_dec, h_q, hd).transpose(1, 0, 2)
        ck = (enc @ w_ck.T).reshape(t_enc, h_q, hd).transpose(1, 0, 2)
        cv = (enc @ w_cv.T).reshape(t_enc, h_q, hd).transpose(1, 0, 2)
        cq = rms64(cq, model.get_weight(lp + "cross_attention.q_norm.weight", overlay=overlay))
        ck = rms64(ck, model.get_weight(lp + "cross_attention.k_norm.weight", overlay=overlay))
        p_c = sm64((cq * inv_sqrt_hd) @ ck.transpose(0, 2, 1))
        ctx_c = (p_c @ cv).transpose(1, 0, 2).reshape(t_dec, cfg.dec_hidden)
        h = h + ctx_c @ model.get_weight(lp + "cross_attention.o_proj.weight", overlay=overlay).T
        # SwiGLU FFN
        xf = rms64(h, model.get_weight(lp + "ffn_norm.weight", overlay=overlay))
        g = xf @ model.get_weight(lp + "ffn.gate_proj.weight", overlay=overlay).T
        u = xf @ model.get_weight(lp + "ffn.up_proj.weight", overlay=overlay).T
        silu_g = g / (1.0 + np.exp(-np.clip(g, -60.0, 60.0)))
        h = h + (silu_g * u) @ model.get_weight(lp + "ffn.down_proj.weight", overlay=overlay).T
    return h


def _rel_error(a: np.ndarray, b: np.ndarray) -> float:
    denom = max(float(np.linalg.norm(a)), float(np.linalg.norm(b)), 1e-12)
    return float(np.linalg.norm(a - b) / denom)


def test_tokenizer_vocab_prompt_and_byte_fallback() -> None:
    vocab = _make_synthetic_vocab()
    ctc_vocab = ["<unk>", "\u2581hi", "<blank>"]
    tok = CohereTokenizer.from_vocab(vocab, ctc_id_to_piece=ctc_vocab)

    assert tok.vocab_size == len(vocab)
    assert tok.eos_id == vocab.index("<|endoftext|>")
    assert tok.bos_id == vocab.index("<|startoftranscript|>")
    assert tok.pad_id == vocab.index("<pad>")
    assert tok.nospeech_id == vocab.index("<|nospeech|>")
    assert tok.startofcontext_id == vocab.index("<|startofcontext|>")
    assert tok.pnc_id == vocab.index("<|pnc|>")
    assert tok.nopnc_id == vocab.index("<|nopnc|>")
    assert tok.clean_id == vocab.index("<|clean|>")
    assert tok.verbatim_id == vocab.index("<|verbatim|>")
    assert tok.unklang_id == vocab.index("<|unklang|>")
    assert tok.space_prefix_id == vocab.index("\u2581")
    assert tok.ctc_vocab_size == 3
    assert tok.ctc_blank_id == 2
    assert tok.ctc_id_to_token(1) == "\u2581hi"

    prompt_ids = tok.build_prompt_ids(PromptSpec(language="en", transcript_mode=TranscriptMode.CLEAN))
    assert prompt_ids == [
        tok.space_prefix_id,
        tok.startofcontext_id,
        tok.bos_id,
        tok.pnc_id,
        tok.clean_id,
        tok.token_to_id("<|en|>"),
    ]

    # Byte-fallback UTF-8 ("café") + special token skipping
    ids = [
        tok.bos_id,
        tok.token_to_id("\u2581caf"),
        tok.token_to_id("<0xC3>"),
        tok.token_to_id("<0xA9>"),
        tok.token_to_id("\u2581world"),
        tok.token_to_id("!"),
        tok.eos_id,
    ]
    assert tok.decode(ids, skip_special=True) == "café world!"
    assert "<|endoftext|>" in tok.decode(ids, skip_special=False)

    with pytest.raises(KeyError):
        CohereTokenizer.from_vocab(["<unk>", "<pad>"])


def test_telescoping_residual_law_fp64() -> None:
    model = _make_synthetic_model(seed=101)
    rng = np.random.default_rng(102)
    enc_bridged = rng.normal(size=(7, model.cfg.dec_hidden)).astype(np.float64)
    tok_ids = model.tokenizer.build_prompt_ids(PromptSpec(language="en")) + [
        model.tokenizer.token_to_id("\u2581hello"),
        model.tokenizer.token_to_id("\u2581world"),
    ]

    trace = model.forward_decoder(tok_ids, enc_bridged, prompt_len=6)
    assert isinstance(trace, DecoderForwardTrace)
    assert trace.hidden_states.shape == (model.cfg.dec_layers + 1, len(tok_ids), model.cfg.dec_hidden)
    assert trace.self_deltas.shape == (model.cfg.dec_layers, model.cfg.dec_q_heads, len(tok_ids), model.cfg.dec_hidden)
    assert trace.cross_deltas.shape == (model.cfg.dec_layers, model.cfg.dec_q_heads, len(tok_ids), model.cfg.dec_hidden)
    assert trace.ffn_deltas.shape == (model.cfg.dec_layers, len(tok_ids), model.cfg.dec_hidden)
    assert trace.logits.shape == (len(tok_ids), model.cfg.dec_vocab)

    # Full end-to-end telescoping residual identity
    reconstructed = (
        trace.hidden_states[0]
        + np.sum(trace.self_deltas, axis=(0, 1))
        + np.sum(trace.cross_deltas, axis=(0, 1))
        + np.sum(trace.ffn_deltas, axis=0)
    )
    max_err = float(np.max(np.abs(trace.hidden_states[-1] - reconstructed)))
    assert max_err < 1e-12, f"Telescoping residual law violated: max_err={max_err:.3e}"

    # Per-layer telescoping check
    for l_idx in range(model.cfg.dec_layers):
        step_rec = (
            trace.hidden_states[l_idx]
            + np.sum(trace.self_deltas[l_idx], axis=0)
            + np.sum(trace.cross_deltas[l_idx], axis=0)
            + trace.ffn_deltas[l_idx]
        )
        assert float(np.max(np.abs(trace.hidden_states[l_idx + 1] - step_rec))) < 1e-12


def test_rmsnorm_vjp_finite_difference_fp64() -> None:
    rng = np.random.default_rng(201)
    x = rng.normal(size=(5, 16)).astype(np.float64)
    w = (1.0 + 0.2 * rng.normal(size=(16,))).astype(np.float64)
    g = rng.normal(size=(3, 5, 16)).astype(np.float64)  # Batched leading dim B=3 broadcast over x
    eps = 1e-6

    def rms_fwd(arr: np.ndarray) -> np.ndarray:
        ms = np.mean(arr * arr, axis=-1, keepdims=True)
        return arr / np.sqrt(ms + eps) * w

    analytic = rmsnorm_vjp(x, w, g, eps)
    assert analytic.shape == (3, 5, 16)

    h_fd = 1e-6
    num = np.zeros_like(analytic)
    for t in range(x.shape[0]):
        for d in range(x.shape[1]):
            xp = x.copy()
            xm = x.copy()
            xp[t, d] += h_fd
            xm[t, d] -= h_fd
            dy = (rms_fwd(xp) - rms_fwd(xm)) / (2.0 * h_fd)
            num[:, t, d] = np.sum(g * dy[None, :, :], axis=(1, 2))

    err = _rel_error(analytic, num)
    assert err < 1e-8, f"rmsnorm_vjp finite-diff rel error {err:.3e} >= 1e-8"


def test_apply_rope_1d_vjp_finite_difference_fp64() -> None:
    rng = np.random.default_rng(202)
    x = rng.normal(size=(2, 6, 8)).astype(np.float64)
    g = rng.normal(size=(3, 2, 6, 8)).astype(np.float64)
    theta = 10000.0
    offset = 5

    def rope_fwd(arr: np.ndarray) -> np.ndarray:
        half = arr.shape[-1] // 2
        inv_freq = theta ** (-np.arange(0, arr.shape[-1], 2, dtype=np.float64) / float(arr.shape[-1]))
        angles = np.arange(offset, offset + arr.shape[-2], dtype=np.float64)[:, None] * inv_freq[None, :]
        c, s = np.cos(angles), np.sin(angles)
        return np.concatenate(
            [arr[..., :half] * c - arr[..., half:] * s, arr[..., half:] * c + arr[..., :half] * s],
            axis=-1,
        )

    analytic = apply_rope_1d_vjp(g, theta=theta, offset=offset)
    assert analytic.shape == g.shape

    # Adjoint identity <g, R(x)> == <R^T(g), x> holds to machine precision for linear orthogonal operators!
    lhs = np.einsum("bhtd,htd->b", g, rope_fwd(x))
    rhs = np.einsum("bhtd,htd->b", analytic, x)
    assert float(np.max(np.abs(lhs - rhs))) < 1e-12

    # Plus explicit central finite-difference spot check
    h_fd = 1e-6
    num = np.zeros_like(analytic)
    for h_idx in range(x.shape[0]):
        for t in range(x.shape[1]):
            for d in range(x.shape[2]):
                xp = x.copy()
                xm = x.copy()
                xp[h_idx, t, d] += h_fd
                xm[h_idx, t, d] -= h_fd
                dy = (rope_fwd(xp) - rope_fwd(xm)) / (2.0 * h_fd)
                num[:, h_idx, t, d] = np.sum(g * dy[None, :, :, :], axis=(1, 2, 3))
    assert _rel_error(analytic, num) < 1e-8


@pytest.mark.parametrize("batched", [False, True])
def test_decoder_vjp_finite_difference_all_layers_and_enc_bridged_fp64(batched: bool) -> None:
    model = _make_synthetic_model(seed=303)
    rng = np.random.default_rng(304)
    t_enc = 5
    enc_bridged = rng.normal(size=(t_enc, model.cfg.dec_hidden)).astype(np.float64)
    tok_ids = model.tokenizer.build_prompt_ids(PromptSpec(language="en")) + [
        model.tokenizer.token_to_id("\u2581hello"),
        model.tokenizer.token_to_id("\u2581world"),
    ]
    t_dec = len(tok_ids)
    overlay = WeightOverlay(
        head_scales={("self", 1, 2): 0.4, ("cross", 2, 0): 1.7},
        delta_weights={
            "transf_decoder._decoder.layers.0.ffn.down_proj.weight": rng.normal(
                size=(model.cfg.dec_hidden, model.cfg.dec_ffn)
            ) * 0.05
        },
    )

    trace = model.forward_decoder(tok_ids, enc_bridged, prompt_len=6, overlay=overlay)
    if batched:
        cot = rng.normal(size=(3, t_dec, model.cfg.dec_hidden)).astype(np.float64)
    else:
        cot = rng.normal(size=(t_dec, model.cfg.dec_hidden)).astype(np.float64)

    grad_h, grad_enc = model.decoder_vjp(trace, enc_bridged, cot, overlay=overlay)
    if batched:
        assert grad_h.shape == (3, model.cfg.dec_layers + 1, t_dec, model.cfg.dec_hidden)
        assert grad_enc.shape == (3, t_enc, model.cfg.dec_hidden)
    else:
        assert grad_h.shape == (model.cfg.dec_layers + 1, t_dec, model.cfg.dec_hidden)
        assert grad_enc.shape == (t_enc, model.cfg.dec_hidden)

    h_fd = 1e-6

    # 1. Verify gradient wrt EVERY layer hidden state h_l (l = 0 .. L_dec)
    for l_idx in range(model.cfg.dec_layers + 1):
        h_base = trace.hidden_states[l_idx]
        num_l = np.zeros_like(grad_h[:, l_idx] if batched else grad_h[l_idx])
        for t in range(t_dec):
            for d in range(model.cfg.dec_hidden):
                hp = h_base.copy()
                hm = h_base.copy()
                hp[t, d] += h_fd
                hm[t, d] -= h_fd
                out_p = _forward_decoder_from_layer(model, l_idx, hp, enc_bridged, overlay=overlay)
                out_m = _forward_decoder_from_layer(model, l_idx, hm, enc_bridged, overlay=overlay)
                dout = (out_p - out_m) / (2.0 * h_fd)
                if batched:
                    num_l[:, t, d] = np.sum(cot * dout[None, :, :], axis=(1, 2))
                else:
                    num_l[t, d] = float(np.sum(cot * dout))
        analytic_l = grad_h[:, l_idx] if batched else grad_h[l_idx]
        err = _rel_error(analytic_l, num_l)
        assert err < 1e-6, f"decoder_vjp layer {l_idx} rel_error={err:.3e} >= 1e-6"

    # 2. Verify gradient wrt enc_bridged
    num_enc = np.zeros_like(grad_enc)
    for te in range(t_enc):
        for d in range(model.cfg.dec_hidden):
            ep = enc_bridged.copy()
            em = enc_bridged.copy()
            ep[te, d] += h_fd
            em[te, d] -= h_fd
            out_p = _forward_decoder_from_layer(model, 0, trace.hidden_states[0], ep, overlay=overlay)
            out_m = _forward_decoder_from_layer(model, 0, trace.hidden_states[0], em, overlay=overlay)
            dout = (out_p - out_m) / (2.0 * h_fd)
            if batched:
                num_enc[:, te, d] = np.sum(cot * dout[None, :, :], axis=(1, 2))
            else:
                num_enc[te, d] = float(np.sum(cot * dout))
    err_enc = _rel_error(grad_enc, num_enc)
    assert err_enc < 1e-6, f"decoder_vjp enc_bridged rel_error={err_enc:.3e} >= 1e-6"


def test_decoder_vjp_causal_mask_blocks_future_gradients() -> None:
    model = _make_synthetic_model(seed=401)
    rng = np.random.default_rng(402)
    enc_bridged = rng.normal(size=(4, model.cfg.dec_hidden)).astype(np.float64)
    tok_ids = model.tokenizer.build_prompt_ids(PromptSpec(language="en")) + [
        model.tokenizer.token_to_id("\u2581hello"),
        model.tokenizer.token_to_id("\u2581world"),
    ]
    trace = model.forward_decoder(tok_ids, enc_bridged, prompt_len=6)

    # Non-zero cotangent strictly at position t=2 -> future positions t=3..7 MUST have exact 0 gradient at every layer!
    cot = np.zeros((len(tok_ids), model.cfg.dec_hidden), dtype=np.float64)
    cot[2] = rng.normal(size=(model.cfg.dec_hidden,))
    grad_h, _ = model.decoder_vjp(trace, enc_bridged, cot)
    assert float(np.max(np.abs(grad_h[:, 3:, :]))) == 0.0
    assert float(np.linalg.norm(grad_h[0, :3, :])) > 0.0


def test_weight_overlay_head_scales_equals_materialized_delta_weights() -> None:
    model = _make_synthetic_model(seed=501)
    rng = np.random.default_rng(502)
    enc_bridged = rng.normal(size=(5, model.cfg.dec_hidden)).astype(np.float64)
    tok_ids = model.tokenizer.build_prompt_ids(PromptSpec(language="en")) + [
        model.tokenizer.token_to_id("\u2581hello"),
    ]

    # Test both pure head_scales and merged (head_scales + delta_weights touching the SAME o_proj)
    ov_a = WeightOverlay(head_scales={("self", 0, 1): 0.25, ("cross", 1, 3): 0.0, ("cross", 2, 2): 1.5})
    ov_b = WeightOverlay(
        head_scales={("self", 0, 1): 2.0},
        delta_weights={
            "transf_decoder._decoder.layers.0.self_attention.o_proj.weight": rng.normal(
                size=(model.cfg.dec_hidden, model.cfg.dec_q_heads * model.cfg.dec_head_dim)
            ) * 0.03,
            "transf_decoder._decoder.layers.1.ffn.up_proj.weight": rng.normal(
                size=(model.cfg.dec_ffn, model.cfg.dec_hidden)
            ) * 0.03,
        },
    )
    merged = ov_a.merge(ov_b)
    assert merged.head_scales[("self", 0, 1)] == pytest.approx(0.5)

    deltas = merged.to_delta_weights(model)
    ov_materialized = WeightOverlay(delta_weights=deltas)

    tr_direct = model.forward_decoder(tok_ids, enc_bridged, prompt_len=6, overlay=merged)
    tr_mat = model.forward_decoder(tok_ids, enc_bridged, prompt_len=6, overlay=ov_materialized)

    assert float(np.max(np.abs(tr_direct.logits - tr_mat.logits))) < 1e-12
    assert float(np.max(np.abs(tr_direct.hidden_states - tr_mat.hidden_states))) < 1e-12
    assert float(np.max(np.abs(tr_direct.self_deltas - tr_mat.self_deltas))) < 1e-12
    assert float(np.max(np.abs(tr_direct.cross_deltas - tr_mat.cross_deltas))) < 1e-12
    # Abated head ("cross", 1, 3) with scale 0.0 must contribute exact zero delta
    assert float(np.max(np.abs(tr_direct.cross_deltas[1, 3]))) == 0.0

    cot = rng.normal(size=(len(tok_ids), model.cfg.dec_hidden)).astype(np.float64)
    gh_d, ge_d = model.decoder_vjp(tr_direct, enc_bridged, cot, overlay=merged)
    gh_m, ge_m = model.decoder_vjp(tr_mat, enc_bridged, cot, overlay=ov_materialized)
    assert float(np.max(np.abs(gh_d - gh_m))) < 1e-12
    assert float(np.max(np.abs(ge_d - ge_m))) < 1e-12

    # Empty overlay is identity
    tr_base = model.forward_decoder(tok_ids, enc_bridged, prompt_len=6)
    tr_empty = model.forward_decoder(tok_ids, enc_bridged, prompt_len=6, overlay=WeightOverlay.empty())
    assert float(np.max(np.abs(tr_base.logits - tr_empty.logits))) == 0.0

    # Fail loud on invalid overlay
    with pytest.raises(ValueError):
        WeightOverlay(head_scales={("bad", 0, 0): 1.0})
    with pytest.raises(ValueError):
        model.forward_decoder(tok_ids, enc_bridged, overlay=WeightOverlay(head_scales={("self", 99, 0): 1.0}))


def test_decode_greedy_step0_eos_and_kv_cache_parity() -> None:
    model = _make_synthetic_model(seed=601)
    rng = np.random.default_rng(602)
    enc_bridged = rng.normal(size=(6, model.cfg.dec_hidden)).astype(np.float64)
    prompt = PromptSpec(language="en")
    prompt_ids = model.tokenizer.build_prompt_ids(prompt)

    # 1. Force immediate step-0 EOS via overlay on unembed row of eos_id
    tr0 = model.forward_decoder(prompt_ids, enc_bridged, prompt_len=6)
    fn_last = tr0.final_normed[-1]
    emb_delta = np.zeros_like(model.unembed_matrix())
    emb_delta[model.tokenizer.eos_id] = 100.0 * fn_last / max(float(np.linalg.norm(fn_last)), 1e-6)
    eos_ov = WeightOverlay(delta_weights={"transf_decoder._decoder.embedding.token_embedding.weight": emb_delta})

    gen_ids, text, trace = model.decode_greedy(enc_bridged, prompt, max_new_tokens=16, overlay=eos_ov)
    assert gen_ids == []
    assert text == ""
    assert trace.token_ids == tuple(prompt_ids)
    assert trace.prompt_len == 6
    assert int(np.argmax(trace.logits[-1])) == model.tokenizer.eos_id

    # 2. Multi-step greedy decode matches full forward_decoder argmax at every position
    gen_ids2, text2, trace2 = model.decode_greedy(enc_bridged, prompt, max_new_tokens=5)
    assert isinstance(text2, str)
    assert trace2.token_ids == tuple(prompt_ids + gen_ids2)
    for step, emitted in enumerate(gen_ids2):
        assert int(np.argmax(trace2.logits[6 - 1 + step])) == emitted


def test_synthetic_encode_with_aux_heads() -> None:
    model = _make_synthetic_model(seed=701)
    rng = np.random.default_rng(702)
    pcm = (rng.normal(size=(160 * 32,)) * 0.1).astype(np.float32)

    enc_trace = model.encode(pcm, compute_aux=True)
    assert isinstance(enc_trace, EncoderTrace)
    t_mel = pcm.size // 160
    t_enc = (((t_mel + 1) // 2 + 1) // 2 + 1) // 2
    assert enc_trace.mel.shape == (t_mel, model.cfg.mel_bins)
    assert enc_trace.enc_out.shape == (t_enc, model.cfg.enc_hidden)
    assert enc_trace.enc_bridged.shape == (t_enc, model.cfg.dec_hidden)
    assert enc_trace.layer_rms.shape == (model.cfg.enc_layers + 1, t_enc)
    assert enc_trace.ctc_logits is not None and enc_trace.ctc_logits.shape == (t_enc, model.cfg.ctc_vocab)
    assert enc_trace.boundary_probs is not None and enc_trace.boundary_probs.shape == (t_mel,)
    assert np.all(enc_trace.boundary_probs >= 0.0) and np.all(enc_trace.boundary_probs <= 1.0)
    assert np.all(np.isfinite(enc_trace.enc_bridged))
    for frame_idx, tok_id, piece, prob in enc_trace.ctc_tokens:
        assert 0 <= frame_idx < t_enc
        assert tok_id != model.tokenizer.ctc_blank_id
        assert isinstance(piece, str) and len(piece) > 0
        assert 0.0 <= prob <= 1.0

    enc_no_aux = model.encode(pcm, compute_aux=False)
    assert enc_no_aux.ctc_logits is None
    assert enc_no_aux.ctc_tokens == ()
    assert enc_no_aux.boundary_probs is None
    assert float(np.max(np.abs(enc_no_aux.enc_bridged - enc_trace.enc_bridged))) == 0.0


def test_real_cohere_nano_parity_on_sample_en() -> None:
    if not (_COHERE_NANO_DIR / "model.stock.safetensors").is_file():
        pytest.skip(f"Local Cohere Nano checkpoint absent at {_COHERE_NANO_DIR}")
    if not _SAMPLE_EN_WAV.is_file():
        pytest.skip(f"Fixture audio absent at {_SAMPLE_EN_WAV}")

    model = CohereReferenceModel.from_dir(_COHERE_NANO_DIR, compute_dtype=np.float32)
    assert len(model.checkpoint_sha256) == 64
    assert model.cfg.enc_layers == 24 and model.cfg.dec_layers == 4
    assert model.tokenizer.vocab_size == model.cfg.dec_vocab

    with wave.open(str(_SAMPLE_EN_WAV), "rb") as wf:
        assert wf.getnchannels() == 1 and wf.getsampwidth() == 2 and wf.getframerate() == 16000
        pcm = np.frombuffer(wf.readframes(wf.getnframes()), dtype=np.int16).astype(np.float32) / 32768.0

    enc_trace = model.encode(pcm, compute_aux=True)
    assert enc_trace.enc_out.shape[1] == model.cfg.enc_hidden
    assert enc_trace.enc_bridged.shape[1] == model.cfg.dec_hidden
    assert enc_trace.ctc_logits is not None and enc_trace.ctc_logits.shape[1] == model.cfg.ctc_vocab
    assert enc_trace.boundary_probs is not None and enc_trace.boundary_probs.shape == (enc_trace.mel.shape[0],)
    assert np.all(np.isfinite(enc_trace.enc_bridged))

    gen_ids, text, dec_trace = model.decode_greedy(
        enc_trace.enc_bridged,
        PromptSpec(language="en", transcript_mode=TranscriptMode.CLEAN),
        max_new_tokens=64,
    )
    assert text == _EXPECTED_SAMPLE_EN, f"Transcript mismatch: {text!r} != {_EXPECTED_SAMPLE_EN!r}"
    assert len(gen_ids) > 10
    assert dec_trace.prompt_len == 6
    assert int(np.argmax(dec_trace.logits[-1])) == model.tokenizer.eos_id

    # Verify analytical VJP executes cleanly on the real checkpoint trace
    cot = np.zeros_like(dec_trace.hidden_states[-1], dtype=np.float64)
    cot[-1] = 1.0
    grad_h, grad_enc = model.decoder_vjp(dec_trace, enc_trace.enc_bridged, cot)
    assert grad_h.shape == dec_trace.hidden_states.shape
    assert grad_enc.shape == enc_trace.enc_bridged.shape
    assert np.all(np.isfinite(grad_h)) and np.all(np.isfinite(grad_enc))
    assert float(np.linalg.norm(grad_enc)) > 0.0
