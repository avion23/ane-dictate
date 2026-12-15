"""Tests for `CohereAsrAdapter`, FP64 sub-block VJP, vectorized `o_proj`, `ActivationPatch`, and v2 trace CLI."""

from __future__ import annotations

import json
import wave
from pathlib import Path

import numpy as np
import pytest

from ane_weights import cli
from ane_weights.cohere import trace_cli
from ane_weights.cohere.adapter import CohereAsrAdapter
from ane_weights.cohere.reference import CohereReferenceModel, CohereTokenizer
from ane_weights.cohere.spec import CohereConfig, PromptSpec, TranscriptMode
from ane_weights.interp.protocol import ActivationPatch, AsrDecoderAdapter, SubblockCotangents
from ane_weights.interp.solver import collect_speech_covariances
from ane_weights.safetensors_io import STOCK_SAFETENSORS_NAME, save_safetensors_numpy


def _build_tiny_cohere_parts(
    seed: int = 20261215,
    *,
    compute_dtype: np.dtype = np.float64,
    extra_vocab: tuple[str, ...] = (),
) -> tuple[CohereConfig, dict[str, np.ndarray], CohereTokenizer, list[str]]:
    rng = np.random.default_rng(seed)
    vocab_tokens = [
        "<pad>",
        "<|nospeech|>",
        "<|pad|>",
        "<|endoftext|>",
        "<|startoftranscript|>",
        "<|pnc|>",
        "<|nopnc|>",
        "<|startofcontext|>",
        "<|clean|>",
        "<|verbatim|>",
        "<|en|>",
        "<|de|>",
        "<|fr|>",
        "<|unklang|>",
        "\u2581",
        "\u2581hello",
        "\u2581world",
        "\u2581Yeah",
        ".",
    ]
    for tok_s in extra_vocab:
        if tok_s not in vocab_tokens:
            vocab_tokens.append(tok_s)
    while len(vocab_tokens) < max(40, len(vocab_tokens)):
        vocab_tokens.append(f"\u2581w{len(vocab_tokens)}")
    tok = CohereTokenizer.from_vocab(vocab_tokens)

    cfg = CohereConfig(
        enc_layers=1,
        enc_hidden=16,
        enc_heads=2,
        enc_ffn=32,
        conv_kernel=5,
        subsampling_factor=8,
        subsampling_channels=8,
        mel_bins=16,
        dec_layers=2,
        dec_hidden=16,
        dec_q_heads=4,
        dec_kv_heads=2,
        dec_head_dim=4,
        dec_ffn=24,
        dec_vocab=len(vocab_tokens),
        rms_norm_eps=1e-6,
        rope_theta=10000.0,
        ffn_residual_scale=0.5,
        ctc_layer=0,
        wb_layer=0,
    )

    h_enc, f_enc = cfg.enc_hidden, cfg.enc_ffn
    d_dec, f_dec = cfg.dec_hidden, cfg.dec_ffn
    q_dim = cfg.dec_q_heads * cfg.dec_head_dim
    kv_dim = cfg.dec_kv_heads * cfg.dec_head_dim
    sub_c = cfg.subsampling_channels

    def _w(*shape: int, scale: float = 0.2) -> np.ndarray:
        return (rng.standard_normal(shape) * scale).astype(compute_dtype)

    def _ones(*shape: int) -> np.ndarray:
        return (1.0 + 0.1 * rng.standard_normal(shape)).astype(compute_dtype)

    weights: dict[str, np.ndarray] = {
        "preprocessor.featurizer.fb": (np.abs(rng.standard_normal((1, cfg.mel_bins, 257))) * 0.05 + 1e-4).astype(
            compute_dtype
        ),
        "preprocessor.featurizer.window": np.hanning(400).astype(compute_dtype),
        "encoder.pre_encode.conv.0.weight": _w(sub_c, 1, 3, 3, scale=0.1),
        "encoder.pre_encode.conv.0.bias": np.zeros((sub_c,), dtype=compute_dtype),
        "encoder.pre_encode.conv.2.weight": _w(sub_c, 1, 3, 3, scale=0.1),
        "encoder.pre_encode.conv.2.bias": np.zeros((sub_c,), dtype=compute_dtype),
        "encoder.pre_encode.conv.3.weight": _w(sub_c, sub_c, 1, 1, scale=0.1),
        "encoder.pre_encode.conv.3.bias": np.zeros((sub_c,), dtype=compute_dtype),
        "encoder.pre_encode.conv.5.weight": _w(sub_c, 1, 3, 3, scale=0.1),
        "encoder.pre_encode.conv.5.bias": np.zeros((sub_c,), dtype=compute_dtype),
        "encoder.pre_encode.conv.6.weight": _w(sub_c, sub_c, 1, 1, scale=0.1),
        "encoder.pre_encode.conv.6.bias": np.zeros((sub_c,), dtype=compute_dtype),
        "encoder.pre_encode.out.weight": _w(h_enc, sub_c * (cfg.mel_bins // 8), scale=0.1),
        "encoder.pre_encode.out.bias": np.zeros((h_enc,), dtype=compute_dtype),
        "encoder.final_norm.weight": _ones(h_enc),
        "transf_decoder._decoder.encoder_bridge.weight": _w(d_dec, h_enc, scale=0.2),
        "transf_decoder._decoder.embedding.token_embedding.weight": _w(cfg.dec_vocab, d_dec, scale=0.35),
        "transf_decoder._decoder.final_norm.weight": _ones(d_dec),
    }

    for i in range(cfg.enc_layers):
        p = f"encoder.layers.{i}."
        for ff in ("feed_forward1", "feed_forward2"):
            weights[p + f"norm_{ff}.weight"] = _ones(h_enc)
            weights[p + f"{ff}.gate_proj.weight"] = _w(f_enc, h_enc, scale=0.1)
            weights[p + f"{ff}.gate_proj.bias"] = np.zeros((f_enc,), dtype=compute_dtype)
            weights[p + f"{ff}.up_proj.weight"] = _w(f_enc, h_enc, scale=0.1)
            weights[p + f"{ff}.up_proj.bias"] = np.zeros((f_enc,), dtype=compute_dtype)
            weights[p + f"{ff}.down_proj.weight"] = _w(h_enc, f_enc, scale=0.1)
            weights[p + f"{ff}.down_proj.bias"] = np.zeros((h_enc,), dtype=compute_dtype)
        weights[p + "norm_self_att.weight"] = _ones(h_enc)
        weights[p + "self_attn.linear_q.weight"] = _w(h_enc, h_enc, scale=0.1)
        weights[p + "self_attn.linear_k.weight"] = _w(h_enc, h_enc, scale=0.1)
        weights[p + "self_attn.linear_v.weight"] = _w(h_enc, h_enc, scale=0.1)
        weights[p + "self_attn.q_norm.weight"] = _ones(h_enc // cfg.enc_heads)
        weights[p + "self_attn.k_norm.weight"] = _ones(h_enc // cfg.enc_heads)
        weights[p + "self_attn.linear_out.weight"] = _w(h_enc, h_enc, scale=0.1)
        weights[p + "self_attn.linear_out.bias"] = np.zeros((h_enc,), dtype=compute_dtype)
        weights[p + "norm_conv.weight"] = _ones(h_enc)
        weights[p + "conv.pointwise_conv1.weight"] = _w(2 * h_enc, h_enc, 1, scale=0.1)
        weights[p + "conv.pointwise_conv1.bias"] = np.zeros((2 * h_enc,), dtype=compute_dtype)
        weights[p + "conv.depthwise_conv.weight"] = _w(h_enc, 1, cfg.conv_kernel, scale=0.1)
        weights[p + "conv.depthwise_conv.bias"] = np.zeros((h_enc,), dtype=compute_dtype)
        weights[p + "conv.batch_norm.weight"] = _ones(h_enc)
        weights[p + "conv.batch_norm.bias"] = np.zeros((h_enc,), dtype=compute_dtype)
        weights[p + "conv.batch_norm.running_mean"] = np.zeros((h_enc,), dtype=compute_dtype)
        weights[p + "conv.batch_norm.running_var"] = np.ones((h_enc,), dtype=compute_dtype)
        weights[p + "conv.pointwise_conv2.weight"] = _w(h_enc, h_enc, 1, scale=0.1)
        weights[p + "conv.pointwise_conv2.bias"] = np.zeros((h_enc,), dtype=compute_dtype)

    for i in range(cfg.dec_layers):
        p = f"transf_decoder._decoder.layers.{i}."
        weights[p + "self_norm.weight"] = _ones(d_dec)
        weights[p + "self_attention.q_proj.weight"] = _w(q_dim, d_dec)
        weights[p + "self_attention.k_proj.weight"] = _w(kv_dim, d_dec)
        weights[p + "self_attention.v_proj.weight"] = _w(kv_dim, d_dec)
        weights[p + "self_attention.q_norm.weight"] = _ones(cfg.dec_head_dim)
        weights[p + "self_attention.k_norm.weight"] = _ones(cfg.dec_head_dim)
        weights[p + "self_attention.o_proj.weight"] = _w(d_dec, q_dim)
        weights[p + "cross_norm.weight"] = _ones(d_dec)
        weights[p + "cross_attention.q_proj.weight"] = _w(q_dim, d_dec)
        weights[p + "cross_attention.k_proj.weight"] = _w(q_dim, d_dec)
        weights[p + "cross_attention.v_proj.weight"] = _w(q_dim, d_dec)
        weights[p + "cross_attention.q_norm.weight"] = _ones(cfg.dec_head_dim)
        weights[p + "cross_attention.k_norm.weight"] = _ones(cfg.dec_head_dim)
        weights[p + "cross_attention.o_proj.weight"] = _w(d_dec, q_dim)
        weights[p + "ffn_norm.weight"] = _ones(d_dec)
        weights[p + "ffn.gate_proj.weight"] = _w(f_dec, d_dec)
        weights[p + "ffn.up_proj.weight"] = _w(f_dec, d_dec)
        weights[p + "ffn.down_proj.weight"] = _w(d_dec, f_dec)

    return cfg, weights, tok, vocab_tokens


def _make_tiny_model(
    seed: int = 20261215,
    *,
    compute_dtype: np.dtype = np.float64,
    extra_vocab: tuple[str, ...] = (),
) -> CohereReferenceModel:
    cfg, weights, tok, _ = _build_tiny_cohere_parts(seed=seed, compute_dtype=compute_dtype, extra_vocab=extra_vocab)
    return CohereReferenceModel.from_synthetic(cfg, weights, tok, compute_dtype=compute_dtype)


def _write_synthetic_checkpoint_dir(root: Path, *, seed: int = 77) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    cfg, weights, _tok, vocab_tokens = _build_tiny_cohere_parts(seed=seed, compute_dtype=np.float32)

    hf_cfg = {
        "model_type": "cohere_asr_v2",
        "encoder_config": {
            "hidden_size": cfg.enc_hidden,
            "num_hidden_layers": cfg.enc_layers,
            "num_attention_heads": cfg.enc_heads,
            "intermediate_size": cfg.enc_ffn,
            "conv_kernel_size": cfg.conv_kernel,
            "subsampling_factor": cfg.subsampling_factor,
            "subsampling_conv_channels": cfg.subsampling_channels,
            "num_mel_bins": cfg.mel_bins,
            "rms_norm_eps": cfg.rms_norm_eps,
            "rope_parameters": {"rope_theta": cfg.rope_theta},
        },
        "decoder_config": {
            "vocab_size": cfg.dec_vocab,
            "hidden_size": cfg.dec_hidden,
            "num_hidden_layers": cfg.dec_layers,
            "num_attention_heads": cfg.dec_q_heads,
            "num_key_value_heads": cfg.dec_kv_heads,
            "head_dim": cfg.dec_head_dim,
            "intermediate_size": cfg.dec_ffn,
        },
        "alignment_head_config": {
            "word_timestamp_layer": cfg.ctc_layer,
            "vocab_size": cfg.dec_vocab,
            "word_boundary_layer": cfg.wb_layer,
            "hidden_size": cfg.dec_hidden,
            "kernel_size": 3,
            "word_boundary_dilations": [1, 2],
        },
    }
    (root / "config.json").write_text(json.dumps(hf_cfg, indent=2) + "\n", encoding="utf-8")

    tok_json = {
        "version": "1.0",
        "model": {"vocab": {piece: idx for idx, piece in enumerate(vocab_tokens)}},
        "added_tokens": [
            {"id": idx, "content": piece, "special": piece.startswith("<")}
            for idx, piece in enumerate(vocab_tokens)
            if piece.startswith("<")
        ],
    }
    (root / "tokenizer.json").write_text(json.dumps(tok_json, indent=2) + "\n", encoding="utf-8")
    save_safetensors_numpy(root / STOCK_SAFETENSORS_NAME, {k: v.astype(np.float32) for k, v in weights.items()})
    return root


def _write_wav(path: Path, samples: np.ndarray, sample_rate: int = 16000) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    clipped = np.clip(np.asarray(samples, dtype=np.float64), -1.0, 1.0)
    pcm16 = (clipped * 32767.0).astype("<i2")
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(pcm16.tobytes())
    return path


def test_cohere_asr_adapter_protocol_and_fail_loud_contracts() -> None:
    model = _make_tiny_model(seed=101, compute_dtype=np.float64)
    adapter = CohereAsrAdapter(model)

    assert isinstance(adapter, AsrDecoderAdapter)
    assert adapter.spec.dec_layers == model.cfg.dec_layers
    assert adapter.spec.dec_hidden == model.cfg.dec_hidden
    assert adapter.spec.dec_q_heads == model.cfg.dec_q_heads
    assert adapter.spec.dec_head_dim == model.cfg.dec_head_dim
    assert adapter.spec.dec_ffn == model.cfg.dec_ffn
    assert adapter.spec.dec_vocab == model.cfg.dec_vocab
    assert adapter.eos_id == model.tokenizer.eos_id

    # Prompt handling: None -> clean auto, PromptSpec, and explicit Sequence[int].
    auto_ids = adapter.build_prompt_ids(None)
    assert auto_ids == model.tokenizer.build_prompt_ids(PromptSpec(language=None, transcript_mode=TranscriptMode.CLEAN))
    en_ids = adapter.build_prompt_ids(PromptSpec(language="en"))
    assert adapter.build_prompt_ids(en_ids) == en_ids

    # Silence basin logic (dynamic from vocab, zero magic IDs).
    s_ids = adapter.silence_token_ids()
    assert model.tokenizer.eos_id in s_ids
    assert model.tokenizer.nospeech_id in s_ids
    assert model.tokenizer.space_prefix_id in s_ids
    assert adapter.is_empty_output([], "")
    assert adapter.is_empty_output([model.tokenizer.space_prefix_id], "")
    assert adapter.is_empty_output([model.tokenizer.space_prefix_id, model.tokenizer.eos_id], "")
    hello_id = model.tokenizer.token_to_id("\u2581hello")
    assert not adapter.is_empty_output([hello_id], "hello")
    # Step-1 hallucination after leading '▁' and non-terminating repeated '▁' must never be masked as empty.
    assert not adapter.is_empty_output([model.tokenizer.space_prefix_id, hello_id], "hello")
    assert not adapter.is_empty_output([model.tokenizer.space_prefix_id, model.tokenizer.space_prefix_id], "")

    logits = np.full((model.cfg.dec_vocab,), -5.0, dtype=np.float64)
    logits[model.tokenizer.eos_id] = 1.0
    logits[model.tokenizer.space_prefix_id] = 2.0
    assert adapter.contrast_stop_id(logits) == model.tokenizer.space_prefix_id
    logits[model.tokenizer.eos_id] = 3.0
    assert adapter.contrast_stop_id(logits) == model.tokenizer.eos_id

    # Key helpers & strict fail-loud extract_linear_inputs.
    assert adapter.ffn_down_key(0) == "transf_decoder._decoder.layers.0.ffn.down_proj.weight"
    assert adapter.o_proj_key("self", 1) == "transf_decoder._decoder.layers.1.self_attention.o_proj.weight"
    assert adapter.o_proj_key("cross", 0) == "transf_decoder._decoder.layers.0.cross_attention.o_proj.weight"

    rng = np.random.default_rng(102)
    enc = rng.standard_normal((4, model.cfg.dec_hidden))
    trace = adapter.forward_decoder(en_ids, enc, prompt_len=len(en_ids))
    x_ffn = adapter.extract_linear_inputs(trace, 0, target="ffn_down")
    assert x_ffn.shape == (len(en_ids), model.cfg.dec_ffn)
    x_so = adapter.extract_linear_inputs(trace, 0, target="self_o_proj")
    assert x_so.shape == (len(en_ids), model.cfg.dec_hidden)
    x_co = adapter.extract_linear_inputs(trace, 0, target="cross_o_proj")
    assert x_co.shape == (len(en_ids), model.cfg.dec_hidden)

    class _CachelessTrace:
        layer_caches = ()

    with pytest.raises(KeyError, match="Missing layer_caches"):
        adapter.extract_linear_inputs(_CachelessTrace(), 0, target="ffn_down")


def test_vectorized_o_proj_deltas_match_manual_loop() -> None:
    for dt, tol in ((np.float64, 1e-12), (np.float32, 1e-6)):
        model = _make_tiny_model(seed=202, compute_dtype=dt)
        rng = np.random.default_rng(203)
        enc = rng.standard_normal((5, model.cfg.dec_hidden)).astype(dt)
        toks = model.tokenizer.build_prompt_ids(PromptSpec(language="en")) + [
            model.tokenizer.token_to_id("\u2581hello"),
        ]
        trace = model.forward_decoder(toks, enc, prompt_len=6)

        h_q = model.cfg.dec_q_heads
        hd = model.cfg.dec_head_dim
        for l_idx in range(model.cfg.dec_layers):
            cache = trace.layer_caches[l_idx]
            lp = f"transf_decoder._decoder.layers.{l_idx}."
            w_so = np.asarray(model.get_weight(lp + "self_attention.o_proj.weight"), dtype=np.float64)
            w_co = np.asarray(model.get_weight(lp + "cross_attention.o_proj.weight"), dtype=np.float64)
            s_ctx = np.asarray(cache.self_ctx, dtype=np.float64)
            c_ctx = np.asarray(cache.cross_ctx, dtype=np.float64)
            manual_s = np.stack([s_ctx[h] @ w_so[:, h * hd : (h + 1) * hd].T for h in range(h_q)], axis=0)
            manual_c = np.stack([c_ctx[h] @ w_co[:, h * hd : (h + 1) * hd].T for h in range(h_q)], axis=0)
            assert float(np.max(np.abs(np.asarray(trace.self_deltas[l_idx], dtype=np.float64) - manual_s))) < tol
            assert float(np.max(np.abs(np.asarray(trace.cross_deltas[l_idx], dtype=np.float64) - manual_c))) < tol


def test_decoder_vjp_fp64_subblock_cotangents_match_finite_differences() -> None:
    model = _make_tiny_model(seed=303, compute_dtype=np.float64)
    rng = np.random.default_rng(304)
    enc = rng.standard_normal((4, model.cfg.dec_hidden)).astype(np.float64)
    toks = model.tokenizer.build_prompt_ids(PromptSpec(language="en")) + [
        model.tokenizer.token_to_id("\u2581hello"),
        model.tokenizer.token_to_id("\u2581world"),
    ]
    t_dec = len(toks)
    d_dec = model.cfg.dec_hidden
    trace = model.forward_decoder(toks, enc, prompt_len=6)
    cot = rng.standard_normal((t_dec, d_dec))

    grad_h, grad_enc, sub = model.decoder_vjp(
        trace,
        enc,
        cot,
        compute_enc_grad=True,
        return_subblock_grads=True,
        accumulate_fp64=True,
    )
    assert isinstance(sub, SubblockCotangents)
    assert grad_h.shape == (model.cfg.dec_layers + 1, t_dec, d_dec)
    assert grad_enc.shape == enc.shape
    assert sub.after_self.shape == (model.cfg.dec_layers, t_dec, d_dec)
    assert sub.after_cross.shape == (model.cfg.dec_layers, t_dec, d_dec)
    assert sub.after_ffn.shape == (model.cfg.dec_layers, t_dec, d_dec)

    # Also verify batched 3D input produces identical cotangents.
    grad_h_b, grad_enc_b, sub_b = model.decoder_vjp(
        trace,
        enc,
        cot[None, :, :],
        compute_enc_grad=True,
        return_subblock_grads=True,
        accumulate_fp64=True,
    )
    assert np.allclose(grad_h_b[0], grad_h, atol=1e-13)
    assert np.allclose(grad_enc_b[0], grad_enc, atol=1e-13)
    assert np.allclose(sub_b.after_self[0], sub.after_self, atol=1e-13)
    assert np.allclose(sub_b.after_cross[0], sub.after_cross, atol=1e-13)
    assert np.allclose(sub_b.after_ffn[0], sub.after_ffn, atol=1e-13)

    eps = 1e-6
    pos = t_dec - 2

    def _loss(patch: ActivationPatch | None = None, enc_override: np.ndarray | None = None) -> float:
        tr = model.forward_decoder(
            toks,
            enc if enc_override is None else enc_override,
            prompt_len=6,
            patch=patch,
        )
        return float(np.sum(tr.hidden_states[-1] * cot))

    # 1. Central finite difference on self_deltas, cross_deltas, ffn_deltas, and h_l via ActivationPatch!
    for l_idx in range(model.cfg.dec_layers):
        # a) self_head_deltas[l_idx, head=0, pos] -> must match sub.after_self[l_idx, pos]
        num_self = np.zeros((d_dec,), dtype=np.float64)
        base_sd = trace.self_deltas[l_idx, 0, pos].copy()
        for j in range(d_dec):
            vp, vm = base_sd.copy(), base_sd.copy()
            vp[j] += eps
            vm[j] -= eps
            lp = _loss(ActivationPatch(self_head_deltas={(l_idx, 0, pos): vp}))
            lm = _loss(ActivationPatch(self_head_deltas={(l_idx, 0, pos): vm}))
            num_self[j] = (lp - lm) / (2.0 * eps)
        assert float(np.max(np.abs(sub.after_self[l_idx, pos] - num_self))) < 1e-6

        # b) cross_head_deltas[l_idx, head=1, pos] -> must match sub.after_cross[l_idx, pos]
        num_cross = np.zeros((d_dec,), dtype=np.float64)
        base_cd = trace.cross_deltas[l_idx, 1, pos].copy()
        for j in range(d_dec):
            vp, vm = base_cd.copy(), base_cd.copy()
            vp[j] += eps
            vm[j] -= eps
            lp = _loss(ActivationPatch(cross_head_deltas={(l_idx, 1, pos): vp}))
            lm = _loss(ActivationPatch(cross_head_deltas={(l_idx, 1, pos): vm}))
            num_cross[j] = (lp - lm) / (2.0 * eps)
        assert float(np.max(np.abs(sub.after_cross[l_idx, pos] - num_cross))) < 1e-6

        # c) ffn_deltas[l_idx, pos] -> must match sub.after_ffn[l_idx, pos]
        num_ffn = np.zeros((d_dec,), dtype=np.float64)
        base_fd = trace.ffn_deltas[l_idx, pos].copy()
        for j in range(d_dec):
            vp, vm = base_fd.copy(), base_fd.copy()
            vp[j] += eps
            vm[j] -= eps
            lp = _loss(ActivationPatch(ffn_deltas={(l_idx, pos): vp}))
            lm = _loss(ActivationPatch(ffn_deltas={(l_idx, pos): vm}))
            num_ffn[j] = (lp - lm) / (2.0 * eps)
        assert float(np.max(np.abs(sub.after_ffn[l_idx, pos] - num_ffn))) < 1e-6

        # d) hidden_states[l_idx, pos] -> must match grad_h[l_idx, pos]
        num_hl = np.zeros((d_dec,), dtype=np.float64)
        base_hl = trace.hidden_states[l_idx, pos].copy()
        for j in range(d_dec):
            vp, vm = base_hl.copy(), base_hl.copy()
            vp[j] += eps
            vm[j] -= eps
            lp = _loss(ActivationPatch(hidden_states={(l_idx, pos): vp}))
            lm = _loss(ActivationPatch(hidden_states={(l_idx, pos): vm}))
            num_hl[j] = (lp - lm) / (2.0 * eps)
        assert float(np.max(np.abs(grad_h[l_idx, pos] - num_hl))) < 1e-6

    # 2. Central finite difference on enc_bridged[frame=1].
    num_enc = np.zeros((d_dec,), dtype=np.float64)
    base_ef = enc[1].copy()
    for j in range(d_dec):
        vp, vm = base_ef.copy(), base_ef.copy()
        vp[j] += eps
        vm[j] -= eps
        lp = _loss(ActivationPatch(enc_bridged={1: vp}))
        lm = _loss(ActivationPatch(enc_bridged={1: vm}))
        num_enc[j] = (lp - lm) / (2.0 * eps)
    assert float(np.max(np.abs(grad_enc[1] - num_enc))) < 1e-6

    # 3. FP32 model with accumulate_fp64=True returns FP64 gradients without silent FP32 truncation.
    model32 = _make_tiny_model(seed=303, compute_dtype=np.float32)
    trace32 = model32.forward_decoder(toks, enc.astype(np.float32), prompt_len=6)
    gh32_fp64, ge32_fp64, sub32_fp64 = model32.decoder_vjp(
        trace32,
        enc.astype(np.float32),
        cot.astype(np.float32),
        return_subblock_grads=True,
        accumulate_fp64=True,
    )
    assert gh32_fp64.dtype == np.float64
    assert ge32_fp64.dtype == np.float64
    assert sub32_fp64.after_self.dtype == np.float64
    assert float(np.max(np.abs(gh32_fp64 - grad_h))) < 1e-5


def test_activation_patch_determinism_and_clean_restoration() -> None:
    model = _make_tiny_model(seed=404, compute_dtype=np.float64)
    rng = np.random.default_rng(405)
    prompt = PromptSpec(language="en")
    prompt_ids = model.tokenizer.build_prompt_ids(prompt)
    pos = len(prompt_ids) - 1

    clean_enc = rng.standard_normal((5, model.cfg.dec_hidden)) * 0.8
    corrupt_enc = rng.standard_normal((5, model.cfg.dec_hidden)) * 0.8

    clean_trace = model.forward_decoder(prompt_ids, clean_enc, prompt_len=len(prompt_ids))
    corrupt_trace = model.forward_decoder(prompt_ids, corrupt_enc, prompt_len=len(prompt_ids))
    assert float(np.max(np.abs(clean_trace.logits[pos] - corrupt_trace.logits[pos]))) > 1e-2

    # 1. Patching final hidden state (L_dec, pos) restores clean logits at `pos` identically!
    patch_final = ActivationPatch(hidden_states={(model.cfg.dec_layers, pos): clean_trace.hidden_states[-1, pos]})
    restored_final = model.forward_decoder(prompt_ids, corrupt_enc, prompt_len=len(prompt_ids), patch=patch_final)
    assert np.allclose(restored_final.logits[pos], clean_trace.logits[pos], atol=1e-12)

    # 2. Patching all enc_bridged frames restores full clean trace identically!
    patch_enc = ActivationPatch(enc_bridged={f: clean_enc[f] for f in range(clean_enc.shape[0])})
    restored_enc = model.forward_decoder(prompt_ids, corrupt_enc, prompt_len=len(prompt_ids), patch=patch_enc)
    assert np.allclose(restored_enc.logits, clean_trace.logits, atol=1e-12)

    # 3. Patching all clean sub-block deltas (self + cross + ffn) restores clean logits identically!
    all_self = {
        (l_idx, h, p): clean_trace.self_deltas[l_idx, h, p]
        for l_idx in range(model.cfg.dec_layers)
        for h in range(model.cfg.dec_q_heads)
        for p in range(len(prompt_ids))
    }
    all_cross = {
        (l_idx, h, p): clean_trace.cross_deltas[l_idx, h, p]
        for l_idx in range(model.cfg.dec_layers)
        for h in range(model.cfg.dec_q_heads)
        for p in range(len(prompt_ids))
    }
    all_ffn = {
        (l_idx, p): clean_trace.ffn_deltas[l_idx, p]
        for l_idx in range(model.cfg.dec_layers)
        for p in range(len(prompt_ids))
    }
    restored_blocks = model.forward_decoder(
        prompt_ids,
        corrupt_enc,
        prompt_len=len(prompt_ids),
        patch=ActivationPatch(self_head_deltas=all_self, cross_head_deltas=all_cross, ffn_deltas=all_ffn),
    )
    assert np.allclose(restored_blocks.logits, clean_trace.logits, atol=1e-12)

    # 4. decode_greedy with patch matches clean greedy decode when enc_bridged is patched!
    g_clean, txt_clean, _ = model.decode_greedy(clean_enc, prompt, max_new_tokens=4)
    g_patched, txt_patched, _ = model.decode_greedy(corrupt_enc, prompt, max_new_tokens=4, patch=patch_enc)
    assert g_patched == g_clean
    assert txt_patched == txt_clean


def test_cohere_trace_cli_v2_subcommands_end_to_end(tmp_path: Path) -> None:
    ckpt_a = _write_synthetic_checkpoint_dir(tmp_path / "ckpt_a", seed=501)
    ckpt_b = _write_synthetic_checkpoint_dir(tmp_path / "ckpt_b", seed=502)

    rng = np.random.default_rng(503)
    speech_dir = tmp_path / "speech"
    nonspeech_dir = tmp_path / "nonspeech"
    for i in range(4):
        _write_wav(speech_dir / f"sp_{i}.wav", rng.standard_normal(3200) * 0.25)
        _write_wav(nonspeech_dir / f"ns_{i}.wav", rng.standard_normal(3200) * 0.02)

    clean_wav = speech_dir / "sp_0.wav"
    corrupt_wav = nonspeech_dir / "ns_0.wav"
    parser = cli.build_parser()

    # 1. fit-lens --sketch-probes
    sketch_out = tmp_path / "sketch.json"
    rc_sketch = trace_cli.run_cohere_trace_args(
        parser.parse_args(
            [
                "cohere-trace",
                "fit-lens",
                "--model-dir",
                str(ckpt_a),
                "--audio-dir",
                str(speech_dir),
                "--max-clips",
                "2",
                "--max-new-tokens",
                "3",
                "--sketch-probes",
                "4",
                "--out",
                str(sketch_out),
            ]
        )
    )
    assert rc_sketch == 0
    sketch_data = json.loads(sketch_out.read_text(encoding="utf-8"))
    assert sketch_data["n_probes"] == 4
    assert len(sketch_data["layers"]) == 3

    # 2. trace --mel-occlusion-bands 4 --report-md --report-html
    trace_json = tmp_path / "trace.json"
    trace_md = tmp_path / "trace.md"
    trace_html = tmp_path / "trace.html"
    rc_trace = trace_cli.run_cohere_trace_args(
        parser.parse_args(
            [
                "cohere-trace",
                "trace",
                "--model-dir",
                str(ckpt_a),
                "--wav",
                str(clean_wav),
                "--max-new-tokens",
                "3",
                "--max-vjp-steps",
                "2",
                "--mel-occlusion-bands",
                "4",
                "--json-out",
                str(trace_json),
                "--report-md",
                str(trace_md),
                "--report-html",
                str(trace_html),
            ]
        )
    )
    assert rc_trace == 0
    tr_payload = json.loads(trace_json.read_text(encoding="utf-8"))
    assert tr_payload["mel_occlusion"]["n_freq_bands"] == 4
    assert tr_payload["steps"][0]["jdla_mode"] == "exact_subblock"
    assert "# ASR Mechanistic Trace" in trace_md.read_text(encoding="utf-8")
    assert "<svg" in trace_html.read_text(encoding="utf-8")

    # 3. patch
    patch_json = tmp_path / "patch.json"
    patch_md = tmp_path / "patch.md"
    patch_html = tmp_path / "patch.html"
    rc_patch = trace_cli.run_cohere_trace_args(
        parser.parse_args(
            [
                "cohere-trace",
                "patch",
                "--model-dir",
                str(ckpt_a),
                "--clean-audio",
                str(clean_wav),
                "--corrupt-audio",
                str(corrupt_wav),
                "--top-k",
                "6",
                "--json-out",
                str(patch_json),
                "--report-md",
                str(patch_md),
                "--report-html",
                str(patch_html),
            ]
        )
    )
    assert rc_patch == 0
    patch_payload = json.loads(patch_json.read_text(encoding="utf-8"))
    assert len(patch_payload["entries"]) == 6
    assert "Causal Activation Patching" in patch_md.read_text(encoding="utf-8")
    assert "<svg" in patch_html.read_text(encoding="utf-8")

    # 4. compare
    cmp_json = tmp_path / "compare.json"
    cmp_md = tmp_path / "compare.md"
    cmp_html = tmp_path / "compare.html"
    rc_cmp = trace_cli.run_cohere_trace_args(
        parser.parse_args(
            [
                "cohere-trace",
                "compare",
                "--model-a",
                str(ckpt_a),
                "--model-b",
                str(ckpt_b),
                "--speech-dir",
                str(speech_dir),
                "--max-clips",
                "2",
                "--max-new-tokens",
                "3",
                "--json-out",
                str(cmp_json),
                "--report-md",
                str(cmp_md),
                "--report-html",
                str(cmp_html),
            ]
        )
    )
    assert rc_cmp == 0
    cmp_payload = json.loads(cmp_json.read_text(encoding="utf-8"))
    assert cmp_payload["n_clips"] == 2
    assert "# ASR Checkpoint Comparison Report" in cmp_md.read_text(encoding="utf-8")
    assert "<svg" in cmp_html.read_text(encoding="utf-8")

    # 5. edit-weights --solver sequential-vjp --sim-quant bf16_matrix8 (runs cleanly end-to-end)
    edit_json = tmp_path / "edit.json"
    edit_md = tmp_path / "edit.md"
    edit_html = tmp_path / "edit.html"
    rc_edit = trace_cli.run_cohere_trace_args(
        parser.parse_args(
            [
                "cohere-trace",
                "edit-weights",
                "--model-dir",
                str(ckpt_a),
                "--speech-dir",
                str(speech_dir),
                "--nonspeech-dir",
                str(nonspeech_dir),
                "--lang",
                "en",
                "--solver",
                "sequential-vjp",
                "--sim-quant",
                "bf16_matrix8",
                "--multi-prompt",
                "--trailing-silence",
                "--augment-speech-cov",
                "--max-new-tokens",
                "3",
                "--json-out",
                str(edit_json),
                "--report-md",
                str(edit_md),
                "--report-html",
                str(edit_html),
            ]
        )
    )
    # Random synthetic weights may either pass or fail the strict held-out gate (rc 0 or 1),
    # but the full sequential-vjp + bf16_matrix8 + multi-prompt + report pipeline must execute cleanly!
    assert rc_edit in (0, 1)
    edit_payload = json.loads(edit_json.read_text(encoding="utf-8"))
    assert edit_payload["solver"] == "sequential-vjp"
    assert edit_payload["sim_quant"] == "bf16_matrix8"
    assert edit_payload["multi_prompt"] is True
    assert len(edit_payload["eval_prompts"]) >= 2
    assert "mean_speech_kl" in edit_payload["heldout_after"]
    assert "max_speech_kl" in edit_payload["heldout_after"]
    assert "# ASR Checkpoint Comparison Report" in edit_md.read_text(encoding="utf-8")
    md_text = edit_md.read_text(encoding="utf-8")
    html_text = edit_html.read_text(encoding="utf-8")
    assert "## Multi-Prompt Held-Out Gate Summary" in md_text
    assert "Multi-Prompt Held-Out Gate Summary" in html_text
    for ev_label in edit_payload["eval_prompts"]:
        assert f"`{ev_label}`" in md_text
    assert "<svg" in html_text


def test_multi_prompt_calib_covers_all_eval_languages_and_v2_weights() -> None:
    model_full = _make_tiny_model(
        seed=601,
        compute_dtype=np.float64,
        extra_vocab=("<|es|>", "<|it|>", "<|zh|>"),
    )
    adapter_full = CohereAsrAdapter(model_full)

    vb = 1.5
    for primary in (
        PromptSpec(language="de", transcript_mode=TranscriptMode.CLEAN),
        PromptSpec(language="en", transcript_mode=TranscriptMode.CLEAN),
        PromptSpec(language=None, transcript_mode=TranscriptMode.CLEAN),
        PromptSpec(language="it", transcript_mode=TranscriptMode.CLEAN),
    ):
        calib = trace_cli._build_multi_prompt_calib(primary, verbatim_boost=vb, adapter=adapter_full)
        ev = trace_cli._build_multi_prompt_eval(adapter_full, primary)
        calib_langs = {spec.language for spec, _w in calib if spec.language is not None}
        eval_langs = {spec.language for spec in ev if spec.language is not None}
        assert eval_langs.issubset(calib_langs), f"Uncalibrated eval langs for {primary}: {eval_langs - calib_langs}"

    # Verify exact proven v2 weights and 8 eval modes for standard primary ("de":clean).
    de_primary = PromptSpec(language="de", transcript_mode=TranscriptMode.CLEAN)
    calib_map = {
        trace_cli._prompt_label(spec): weight
        for spec, weight in trace_cli._build_multi_prompt_calib(de_primary, verbatim_boost=vb, adapter=adapter_full)
    }
    assert calib_map == {
        "de:clean": pytest.approx(1.0),
        "fr:clean": pytest.approx(1.2),
        "es:clean": pytest.approx(1.0),
        "en:clean": pytest.approx(1.0),
        "de:verbatim": pytest.approx(1.8 * vb),
        "en:verbatim": pytest.approx(2.5 * vb),
        "auto:verbatim": pytest.approx(1.5 * vb),
    }
    eval_labels = [trace_cli._prompt_label(p) for p in trace_cli._build_multi_prompt_eval(adapter_full, de_primary)]
    assert eval_labels == [
        "auto:clean",
        "en:clean",
        "de:clean",
        "fr:clean",
        "es:clean",
        "auto:verbatim",
        "en:verbatim",
        "de:verbatim",
    ]

    # Tiny tokenizer lacking <|es|> still keeps calib and eval aligned with zero KeyError.
    adapter_tiny = CohereAsrAdapter(_make_tiny_model(seed=602, compute_dtype=np.float64))
    calib_tiny = trace_cli._build_multi_prompt_calib(de_primary, verbatim_boost=vb, adapter=adapter_tiny)
    eval_tiny = trace_cli._build_multi_prompt_eval(adapter_tiny, de_primary)
    assert {p.language for p in eval_tiny if p.language is not None}.issubset(
        {p.language for p, _w in calib_tiny if p.language is not None}
    )


def test_collect_speech_covariances_accepts_preencoded_2d_without_reencoding() -> None:
    model = _make_tiny_model(seed=701, compute_dtype=np.float64)
    adapter = CohereAsrAdapter(model)
    rng = np.random.default_rng(702)
    pcm = (rng.standard_normal(3200) * 0.2).astype(np.float32)
    enc_bridged = model.encode(pcm, compute_aux=False).enc_bridged

    prompts = [
        PromptSpec(language="en", transcript_mode=TranscriptMode.CLEAN),
        PromptSpec(language="de", transcript_mode=TranscriptMode.CLEAN),
        PromptSpec(language="fr", transcript_mode=TranscriptMode.CLEAN),
        PromptSpec(language=None, transcript_mode=TranscriptMode.VERBATIM),
    ]
    ref_covs, ref_toks = collect_speech_covariances(
        adapter,
        [(pcm, p) for p in prompts],
        layers=(0, 1),
        max_new_tokens=3,
    )

    encode_calls = 0
    orig_encode = adapter.encode

    def _counting_encode(audio: np.ndarray, *, compute_aux: bool = False) -> object:
        nonlocal encode_calls
        encode_calls += 1
        return orig_encode(audio, compute_aux=compute_aux)

    adapter.encode = _counting_encode  # type: ignore[method-assign]
    pre_covs, pre_toks = collect_speech_covariances(
        adapter,
        [(enc_bridged, p) for p in prompts],
        layers=(0, 1),
        max_new_tokens=3,
    )
    assert encode_calls == 0
    assert pre_toks == ref_toks
    for ly in (0, 1):
        assert np.allclose(pre_covs[ly].matrix, ref_covs[ly].matrix, atol=1e-12)


def test_language_prefix_inference_prevents_cross_language_prompt_forcing(tmp_path: Path) -> None:
    assert trace_cli._infer_clip_language("zh_cn-foo.wav") == "zh"
    assert trace_cli._infer_clip_language("de_de-1756.wav") == "de"
    assert trace_cli._infer_clip_language("en-us_sample.wav") == "en"
    assert trace_cli._infer_clip_language("sp_0.wav") is None

    # Sibling samples.json overrides unprefixed filenames.
    samples_json = tmp_path / "samples.json"
    samples_json.write_text(
        json.dumps([{"wav": "clip_42.wav", "language": "it_IT"}, {"wav": "clip_99.wav", "lang": "ru"}]),
        encoding="utf-8",
    )
    lang_map = trace_cli._load_clip_language_map(tmp_path)
    assert trace_cli._infer_clip_language("clip_42.wav", lang_map=lang_map) == "it"
    assert trace_cli._infer_clip_language("clip_99.wav", lang_map=lang_map) == "ru"

    model = _make_tiny_model(
        seed=801,
        compute_dtype=np.float64,
        extra_vocab=("<|es|>", "<|zh|>", "<|it|>"),
    )
    adapter = CohereAsrAdapter(model)
    primary = PromptSpec(language="de", transcript_mode=TranscriptMode.CLEAN)
    calib_prompts = [p for p, _w in trace_cli._build_multi_prompt_calib(primary, verbatim_boost=1.5, adapter=adapter)]
    eval_prompts = trace_cli._build_multi_prompt_eval(adapter, primary)

    rng = np.random.default_rng(802)
    enc_zh = rng.standard_normal((4, model.cfg.dec_hidden))
    enc_de = rng.standard_normal((4, model.cfg.dec_hidden))
    enc_ns = rng.standard_normal((4, model.cfg.dec_hidden))

    baselines, extra_prompts = trace_cli._build_speech_baselines_by_prompt(
        adapter,
        [("zh_cn-foo.wav", enc_zh), ("de_de-1756.wav", enc_de)],
        primary,
        eval_prompts=eval_prompts,
        calib_prompts=calib_prompts,
        multi_prompt=True,
        overlay=None,
        max_new_tokens=2,
    )
    clips_by_prompt = {label: [row[0] for row in rows] for label, rows in baselines.items()}

    # zh_cn-foo.wav must NEVER be forced through fr/de/en/es prompts!
    for forbidden in ("de:clean", "fr:clean", "es:clean", "en:clean", "de:verbatim", "en:verbatim", "auto:verbatim"):
        assert "zh_cn-foo.wav" not in clips_by_prompt.get(forbidden, [])
    assert clips_by_prompt["zh:clean"] == ["zh_cn-foo.wav"]
    assert "zh_cn-foo.wav" in clips_by_prompt["auto:clean"]
    assert "zh:clean" in extra_prompts

    # de_de-1756.wav is evaluated under native de:clean, auto:clean, and calibrated de:verbatim only.
    assert clips_by_prompt["de:clean"] == ["de_de-1756.wav"]
    assert clips_by_prompt["de:verbatim"] == ["de_de-1756.wav"]
    assert "de_de-1756.wav" in clips_by_prompt["auto:clean"]
    for forbidden in ("fr:clean", "es:clean", "en:clean", "en:verbatim", "zh:clean"):
        assert "de_de-1756.wav" not in clips_by_prompt.get(forbidden, [])

    # Multi-prompt eval runs all 8 non-speech modes + native zh:clean speech-only bucket cleanly.
    res = trace_cli._eval_overlay_multi_prompt(
        adapter,
        [("ns_0.wav", enc_ns)],
        baselines,
        eval_prompts,
        overlay=None,
        base_overlay=None,
        max_new_tokens=2,
        extra_speech_prompts=extra_prompts,
    )
    assert res["n_nonspeech"] == len(eval_prompts)
    assert res["per_prompt"]["zh:clean"]["n_nonspeech"] == 0
    assert res["per_prompt"]["zh:clean"]["n_speech"] == 1
    assert res["n_speech"] == 5  # zh:(zh:clean, auto:clean) + de:(de:clean, auto:clean, de:verbatim)
