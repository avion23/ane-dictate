"""End-to-end integration tests wiring CohereReferenceModel + CohereJacobianLens + weight_edit + CLI."""

from __future__ import annotations

import json
import wave
from pathlib import Path

import numpy as np
import pytest

from ane_weights import cli
from ane_weights.cohere import (
    CohereConfig,
    CohereJacobianLens,
    CohereReferenceModel,
    CohereTokenizer,
    PromptSpec,
    TranscriptMode,
    WeightOverlay,
    audit_hallucinations,
    build_head_calming_deltas,
    solve_nullspace_weight_edit,
    trace_cli,
    trace_transcription,
)
from ane_weights.safetensors_io import (
    DERIVED_META_KEY,
    derived_safetensors_metadata,
    save_safetensors_numpy,
)


def _make_synthetic_cohere_model(seed: int = 123) -> CohereReferenceModel:
    """Builds a small valid CohereReferenceModel with a clear non-speech hallucination mode."""
    rng = np.random.default_rng(seed)
    # Construct dynamic vocabulary with required Cohere control tokens + normal word pieces.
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
        "<|unklang|>",
        "\u2581",
        "\u2581hello",
        "\u2581world",
        "\u2581Yeah",
        ".",
    ]
    while len(vocab_tokens) < 48:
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
        dec_q_heads=2,
        dec_kv_heads=1,
        dec_head_dim=8,
        dec_ffn=32,
        dec_vocab=len(vocab_tokens),
        rms_norm_eps=2.44140625e-10,
        rope_theta=10000.0,
        ffn_residual_scale=0.5,
        ctc_layer=0,
        wb_layer=0,
    )

    h_enc = cfg.enc_hidden
    f_enc = cfg.enc_ffn
    d_dec = cfg.dec_hidden
    f_dec = cfg.dec_ffn
    kv_dim = cfg.dec_kv_heads * cfg.dec_head_dim
    mel_bins = cfg.mel_bins
    sub_c = cfg.subsampling_channels

    def _w(*shape: int, scale: float = 0.08) -> np.ndarray:
        return (rng.standard_normal(shape) * scale).astype(np.float64)

    weights: dict[str, np.ndarray] = {
        "preprocessor.featurizer.fb": np.abs(_w(1, mel_bins, 257, scale=0.05)) + 1e-4,
        "preprocessor.featurizer.window": np.hanning(400).astype(np.float64),
        "encoder.pre_encode.conv.0.weight": _w(sub_c, 1, 3, 3),
        "encoder.pre_encode.conv.0.bias": np.zeros((sub_c,), dtype=np.float64),
        "encoder.pre_encode.conv.2.weight": _w(sub_c, 1, 3, 3),
        "encoder.pre_encode.conv.2.bias": np.zeros((sub_c,), dtype=np.float64),
        "encoder.pre_encode.conv.3.weight": _w(sub_c, sub_c, 1, 1),
        "encoder.pre_encode.conv.3.bias": np.zeros((sub_c,), dtype=np.float64),
        "encoder.pre_encode.conv.5.weight": _w(sub_c, 1, 3, 3),
        "encoder.pre_encode.conv.5.bias": np.zeros((sub_c,), dtype=np.float64),
        "encoder.pre_encode.conv.6.weight": _w(sub_c, sub_c, 1, 1),
        "encoder.pre_encode.conv.6.bias": np.zeros((sub_c,), dtype=np.float64),
        "encoder.pre_encode.out.weight": _w(h_enc, sub_c * (mel_bins // 8)),
        "encoder.pre_encode.out.bias": np.zeros((h_enc,), dtype=np.float64),
        "encoder.final_norm.weight": np.ones((h_enc,), dtype=np.float64),
        "transf_decoder._decoder.encoder_bridge.weight": _w(d_dec, h_enc, scale=0.15),
        "transf_decoder._decoder.embedding.token_embedding.weight": _w(cfg.dec_vocab, d_dec, scale=0.25),
        "transf_decoder._decoder.final_norm.weight": np.ones((d_dec,), dtype=np.float64),
    }

    for i in range(cfg.enc_layers):
        p = f"encoder.layers.{i}."
        weights[p + "norm_feed_forward1.weight"] = np.ones((h_enc,), dtype=np.float64)
        weights[p + "feed_forward1.gate_proj.weight"] = _w(f_enc, h_enc)
        weights[p + "feed_forward1.gate_proj.bias"] = np.zeros((f_enc,), dtype=np.float64)
        weights[p + "feed_forward1.up_proj.weight"] = _w(f_enc, h_enc)
        weights[p + "feed_forward1.up_proj.bias"] = np.zeros((f_enc,), dtype=np.float64)
        weights[p + "feed_forward1.down_proj.weight"] = _w(h_enc, f_enc)
        weights[p + "feed_forward1.down_proj.bias"] = np.zeros((h_enc,), dtype=np.float64)
        weights[p + "norm_self_att.weight"] = np.ones((h_enc,), dtype=np.float64)
        weights[p + "self_attn.linear_q.weight"] = _w(h_enc, h_enc)
        weights[p + "self_attn.linear_k.weight"] = _w(h_enc, h_enc)
        weights[p + "self_attn.linear_v.weight"] = _w(h_enc, h_enc)
        weights[p + "self_attn.q_norm.weight"] = np.ones((h_enc // cfg.enc_heads,), dtype=np.float64)
        weights[p + "self_attn.k_norm.weight"] = np.ones((h_enc // cfg.enc_heads,), dtype=np.float64)
        weights[p + "self_attn.linear_out.weight"] = _w(h_enc, h_enc)
        weights[p + "self_attn.linear_out.bias"] = np.zeros((h_enc,), dtype=np.float64)
        weights[p + "norm_conv.weight"] = np.ones((h_enc,), dtype=np.float64)
        weights[p + "conv.pointwise_conv1.weight"] = _w(2 * h_enc, h_enc, 1)
        weights[p + "conv.pointwise_conv1.bias"] = np.zeros((2 * h_enc,), dtype=np.float64)
        weights[p + "conv.depthwise_conv.weight"] = _w(h_enc, 1, cfg.conv_kernel)
        weights[p + "conv.depthwise_conv.bias"] = np.zeros((h_enc,), dtype=np.float64)
        weights[p + "conv.batch_norm.weight"] = np.ones((h_enc,), dtype=np.float64)
        weights[p + "conv.batch_norm.bias"] = np.zeros((h_enc,), dtype=np.float64)
        weights[p + "conv.batch_norm.running_mean"] = np.zeros((h_enc,), dtype=np.float64)
        weights[p + "conv.batch_norm.running_var"] = np.ones((h_enc,), dtype=np.float64)
        weights[p + "conv.pointwise_conv2.weight"] = _w(h_enc, h_enc, 1)
        weights[p + "conv.pointwise_conv2.bias"] = np.zeros((h_enc,), dtype=np.float64)
        weights[p + "norm_feed_forward2.weight"] = np.ones((h_enc,), dtype=np.float64)
        weights[p + "feed_forward2.gate_proj.weight"] = _w(f_enc, h_enc)
        weights[p + "feed_forward2.gate_proj.bias"] = np.zeros((f_enc,), dtype=np.float64)
        weights[p + "feed_forward2.up_proj.weight"] = _w(f_enc, h_enc)
        weights[p + "feed_forward2.up_proj.bias"] = np.zeros((f_enc,), dtype=np.float64)
        weights[p + "feed_forward2.down_proj.weight"] = _w(h_enc, f_enc)
        weights[p + "feed_forward2.down_proj.bias"] = np.zeros((h_enc,), dtype=np.float64)

    for i in range(cfg.dec_layers):
        p = f"transf_decoder._decoder.layers.{i}."
        weights[p + "self_norm.weight"] = np.ones((d_dec,), dtype=np.float64)
        weights[p + "self_attention.q_proj.weight"] = _w(d_dec, d_dec)
        weights[p + "self_attention.k_proj.weight"] = _w(kv_dim, d_dec)
        weights[p + "self_attention.v_proj.weight"] = _w(kv_dim, d_dec)
        weights[p + "self_attention.o_proj.weight"] = _w(d_dec, d_dec)
        weights[p + "self_attention.q_norm.weight"] = np.ones((cfg.dec_head_dim,), dtype=np.float64)
        weights[p + "self_attention.k_norm.weight"] = np.ones((cfg.dec_head_dim,), dtype=np.float64)
        weights[p + "cross_norm.weight"] = np.ones((d_dec,), dtype=np.float64)
        weights[p + "cross_attention.q_proj.weight"] = _w(d_dec, d_dec)
        weights[p + "cross_attention.k_proj.weight"] = _w(d_dec, d_dec)
        weights[p + "cross_attention.v_proj.weight"] = _w(d_dec, d_dec)
        weights[p + "cross_attention.o_proj.weight"] = _w(d_dec, d_dec)
        weights[p + "cross_attention.q_norm.weight"] = np.ones((cfg.dec_head_dim,), dtype=np.float64)
        weights[p + "cross_attention.k_norm.weight"] = np.ones((cfg.dec_head_dim,), dtype=np.float64)
        weights[p + "ffn_norm.weight"] = np.ones((d_dec,), dtype=np.float64)
        weights[p + "ffn.gate_proj.weight"] = _w(f_dec, d_dec)
        weights[p + "ffn.up_proj.weight"] = _w(f_dec, d_dec)
        weights[p + "ffn.down_proj.weight"] = _w(d_dec, f_dec)

    return CohereReferenceModel.from_synthetic(cfg, weights, tok, compute_dtype=np.float64)


def test_end_to_end_reference_lens_trace_and_nullspace_edit(tmp_path: Path) -> None:
    model = _make_synthetic_cohere_model(seed=7)
    prompt = PromptSpec(language="en", transcript_mode=TranscriptMode.CLEAN, punctuate=True)
    rng = np.random.default_rng(99)

    speech_clips = [(f"sp_{i}", (rng.standard_normal(4800) * 0.1).astype(np.float32)) for i in range(4)]
    nonspeech_clips = [(f"ns_{i}", (rng.standard_normal(4800) * 0.005).astype(np.float32)) for i in range(4)]

    # 1. Fit real CohereJacobianLens via CohereReferenceModel.decoder_vjp.
    utterances = []
    for _name, pcm in speech_clips:
        enc = model.encode(pcm, compute_aux=False)
        _gen, _txt, tr = model.decode_greedy(enc.enc_bridged, prompt, max_new_tokens=6)
        utterances.append((enc.enc_bridged, list(tr.token_ids), tr.prompt_len))

    lens = CohereJacobianLens.fit(model, utterances, dim_batch=8, compute_diag=True)
    assert lens.jacobians.shape == (model.cfg.dec_layers + 1, model.cfg.dec_hidden, model.cfg.dec_hidden)
    assert np.allclose(lens.jacobians[-1], np.eye(model.cfg.dec_hidden), atol=1e-12)
    lens_path = lens.save(tmp_path / "lens.npz")
    reloaded = CohereJacobianLens.load(lens_path)
    assert np.array_equal(reloaded.jacobians, lens.jacobians)

    # 2. Trace a single clip with the fitted lens and verify telescoping & JSON roundtrip.
    report = trace_transcription(model, speech_clips[0][1], prompt, lens=reloaded, max_new_tokens=4)
    assert report.telescoping_max_abs_err < 1e-11
    assert len(report.steps) >= 1
    assert report.steps[0].jacobian_lens is not None
    assert len(report.steps[0].encoder_frame_vjp_norm) > 0
    payload = json.loads(json.dumps(report.to_dict()))
    assert payload["telescoping_max_abs_err"] < 1e-11

    # 3. Audit hallucinations & solve null-space + head-calming weight edits directly from calibration pack.
    audit_rep, pack = audit_hallucinations(
        model,
        nonspeech_clips,
        speech_clips,
        prompt,
        lens=reloaded,
        ablate_top_k=2,
        max_new_tokens=4,
    )
    assert audit_rep.n_nonspeech == 4
    assert pack["ffn_input_space"] == "down_proj"
    assert pack["ffn_input_dim"] == model.cfg.dec_ffn

    # Verify head calming delta materialization + overlay execution.
    top_head = audit_rep.head_scores[0]
    o_key = (
        f"transf_decoder._decoder.layers.{top_head.layer}."
        f"{'self_attention' if top_head.kind == 'self' else 'cross_attention'}.o_proj.weight"
    )
    calm_deltas = build_head_calming_deltas(
        {o_key: model.get_weight(o_key)},
        {(top_head.kind, top_head.layer, top_head.head): 0.5},
        model.cfg,
    )
    enc0 = model.encode(speech_clips[0][1], compute_aux=False)
    tr_calm = model.forward_decoder(
        model.tokenizer.build_prompt_ids(prompt),
        enc0.enc_bridged,
        overlay=WeightOverlay(head_scales={}, delta_weights=calm_deltas),
    )
    assert np.all(np.isfinite(tr_calm.logits))

    # If any non-speech clip hallucinated, verify null-space solver runs cleanly on the exact pack tensors.
    if audit_rep.n_hallucinated > 0:
        ly = model.cfg.dec_layers - 1
        key = f"transf_decoder._decoder.layers.{ly}.ffn.down_proj.weight"
        sol = solve_nullspace_weight_edit(
            model.get_weight(key),
            pack["ffn_x_hal"][ly],
            pack["delta_y_eos"][ly],
            pack["ffn_cov_speech"][ly],
            lambda_preserve=10.0,
            max_rel_frob_norm=0.25,
        )
        assert sol.rel_frob_norm <= 0.25 + 1e-12
        assert np.all(np.isfinite(sol.delta_w))


def test_cli_cohere_trace_subcommands_parse() -> None:
    parser = cli.build_parser()
    args_fit = parser.parse_args(
        ["cohere-trace", "fit-lens", "--model-dir", "/tmp/m", "--audio-dir", "/tmp/a", "--out", "/tmp/l.npz"]
    )
    assert args_fit.command == "cohere-trace"
    assert args_fit.trace_action == "fit-lens"

    args_tr = parser.parse_args(["cohere-trace", "trace", "--model-dir", "/tmp/m", "--wav", "/tmp/x.wav"])
    assert args_tr.trace_action == "trace"

    args_aud = parser.parse_args(
        ["cohere-trace", "audit", "--model-dir", "/tmp/m", "--speech-dir", "/tmp/s", "--use-trigger-bank"]
    )
    assert args_aud.trace_action == "audit"

    args_ed = parser.parse_args(
        [
            "cohere-trace",
            "edit",
            "--model-dir",
            "/tmp/m",
            "--speech-dir",
            "/tmp/s",
            "--use-trigger-bank",
            "--strategy",
            "combined",
            "--use-exact-nullspace",
        ]
    )
    assert args_ed.trace_action == "edit"
    assert args_ed.strategy == "combined"
    assert args_ed.solver == "sequential-vjp"
    assert args_ed.sim_quant == "bf16_matrix8"

    args_ed2 = parser.parse_args(
        [
            "cohere-trace",
            "edit-weights",
            "--model-dir",
            "/tmp/m",
            "--speech-dir",
            "/tmp/s",
            "--use-trigger-bank",
            "--multi-prompt",
            "--trailing-silence",
            "--augment-speech-cov",
        ]
    )
    assert args_ed2.trace_action == "edit-weights"
    assert args_ed2.multi_prompt is True

    args_patch = parser.parse_args(
        [
            "cohere-trace",
            "patch",
            "--model-dir",
            "/tmp/m",
            "--clean-audio",
            "/tmp/c.wav",
            "--corrupt-audio",
            "/tmp/x.wav",
        ]
    )
    assert args_patch.trace_action == "patch"

    args_cmp = parser.parse_args(
        [
            "cohere-trace",
            "compare",
            "--model-a",
            "/tmp/a",
            "--model-b",
            "/tmp/b",
            "--audio-dir",
            "/tmp/wavs",
        ]
    )
    assert args_cmp.trace_action == "compare"


def _write_test_wav(path: Path, n_samples: int = 3200) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    pcm = np.zeros(n_samples, dtype="<i2")
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(16000)
        wf.writeframes(pcm.tobytes())


def _write_tiny_cohere_dir(root: Path, *, filename: str, metadata: dict[str, str] | None = None) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    hf_cfg = {
        "model_type": "cohere_asr_v2",
        "encoder_config": {
            "hidden_size": 16,
            "num_hidden_layers": 1,
            "num_attention_heads": 2,
            "intermediate_size": 32,
            "conv_kernel_size": 5,
            "subsampling_factor": 8,
            "subsampling_conv_channels": 8,
            "num_mel_bins": 16,
            "rms_norm_eps": 2.44140625e-10,
            "rope_parameters": {"rope_theta": 10000.0},
        },
        "decoder_config": {
            "vocab_size": 48,
            "hidden_size": 16,
            "num_hidden_layers": 2,
            "num_attention_heads": 2,
            "num_key_value_heads": 1,
            "head_dim": 8,
            "intermediate_size": 32,
        },
        "alignment_head_config": {
            "word_timestamp_layer": 0,
            "vocab_size": 48,
            "word_boundary_layer": 0,
            "hidden_size": 16,
            "kernel_size": 3,
            "word_boundary_dilations": [1, 2, 4, 8],
        },
    }
    (root / "config.json").write_text(json.dumps(hf_cfg), encoding="utf-8")
    save_safetensors_numpy(
        root / filename,
        {"encoder.final_norm.weight": np.ones((16,), dtype=np.float32)},
        metadata=metadata,
    )
    return root


def test_trace_cli_edit_refuses_derived_model_and_small_unsplit_sets(tmp_path: Path) -> None:
    parser = cli.build_parser()
    speech_dir = tmp_path / "speech"
    nonspeech_dir = tmp_path / "nonspeech"
    for i in range(3):
        _write_test_wav(speech_dir / f"sp_{i}.wav")
        _write_test_wav(nonspeech_dir / f"ns_{i}.wav")

    # 1. Refuses derived --model-dir (both canonical "1" and fail-closed non-"1").
    for name, meta in (
        ("derived_canonical", derived_safetensors_metadata("cohere_weight_edit_nullspace", "c" * 64)),
        ("derived_non_one", {DERIVED_META_KEY: "false"}),
    ):
        d_dir = _write_tiny_cohere_dir(tmp_path / name, filename="model.safetensors", metadata=meta)
        args = parser.parse_args(
            [
                "cohere-trace",
                "edit",
                "--model-dir",
                str(d_dir),
                "--speech-dir",
                str(speech_dir),
                "--nonspeech-dir",
                str(nonspeech_dir),
            ]
        )
        with pytest.raises(ValueError, match="Refusing non-stock --model-dir"):
            trace_cli.run_cohere_trace_args(args)

    # 2. Refuses < 4 non-speech clips without explicit --heldout-nonspeech-dir.
    stock_dir = _write_tiny_cohere_dir(tmp_path / "stock", filename="model.stock.safetensors")
    args_small_ns = parser.parse_args(
        [
            "cohere-trace",
            "edit",
            "--model-dir",
            str(stock_dir),
            "--speech-dir",
            str(speech_dir),
            "--nonspeech-dir",
            str(nonspeech_dir),
        ]
    )
    with pytest.raises(ValueError, match="--heldout-nonspeech-dir"):
        trace_cli.run_cohere_trace_args(args_small_ns)

    # 3. With 4 non-speech clips, still refuses < 4 speech clips without --heldout-speech-dir.
    _write_test_wav(nonspeech_dir / "ns_3.wav")
    args_small_sp = parser.parse_args(
        [
            "cohere-trace",
            "edit",
            "--model-dir",
            str(stock_dir),
            "--speech-dir",
            str(speech_dir),
            "--nonspeech-dir",
            str(nonspeech_dir),
        ]
    )
    with pytest.raises(ValueError, match="--heldout-speech-dir"):
        trace_cli.run_cohere_trace_args(args_small_sp)


def test_trace_cli_edit_gate_requires_strict_nonspeech_improvement_and_prints_resolution(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    from types import SimpleNamespace

    stock_dir = _write_tiny_cohere_dir(tmp_path / "stock", filename="model.stock.safetensors")
    speech_dir = tmp_path / "speech"
    nonspeech_dir = tmp_path / "nonspeech"
    for i in range(4):
        _write_test_wav(speech_dir / f"sp_{i}.wav")
        _write_test_wav(nonspeech_dir / f"ns_{i}.wav")

    synth_model = _make_synthetic_cohere_model(seed=17)
    monkeypatch.setattr(trace_cli.CohereReferenceModel, "from_dir", classmethod(lambda cls, _d: synth_model))

    ly = synth_model.cfg.dec_layers - 1
    fake_report = SimpleNamespace(
        n_nonspeech=2,
        n_hallucinated=1,
        hallucination_rate=0.5,
        head_scores=[],
    )
    fake_pack = {
        "ffn_x_hal": {ly: np.ones((2, synth_model.cfg.dec_ffn), dtype=np.float64)},
        "delta_y_eos": {ly: np.ones((2, synth_model.cfg.dec_hidden), dtype=np.float64) * 0.05},
        "ffn_cov_speech": {ly: np.eye(synth_model.cfg.dec_ffn, dtype=np.float64) * 0.01},
    }
    monkeypatch.setattr(trace_cli, "audit_hallucinations", lambda *a, **kw: (fake_report, fake_pack))

    def _make_eval(hr: float, n_hal: int, margin: float) -> dict[str, object]:
        return {
            "n_nonspeech": 2,
            "n_hallucinated": n_hal,
            "hallucination_rate": hr,
            "mean_nonspeech_margin": margin,
            "hallucinated_examples": [],
            "n_speech": 2,
            "speech_exact_match_count": 2,
            "speech_exact_match_rate": 1.0,
            "mean_speech_step0_kl": 0.001,
            "speech_diffs": [],
        }

    parser = cli.build_parser()
    base_argv = [
        "cohere-trace",
        "edit",
        "--model-dir",
        str(stock_dir),
        "--speech-dir",
        str(speech_dir),
        "--nonspeech-dir",
        str(nonspeech_dir),
        "--solver",
        "averaged-lens",
        "--sim-quant",
        "none",
    ]

    # Case 1: Zero-effect edit (identical HR and margin) MUST FAIL gate.
    monkeypatch.setattr(
        trace_cli,
        "_eval_overlay_on_sets",
        lambda *_a, overlay=None, **_kw: _make_eval(0.5, 1, 0.20),
    )
    rc_zero = trace_cli.run_cohere_trace_args(parser.parse_args(base_argv))
    out_zero = capsys.readouterr().out
    assert rc_zero == 1
    assert "N=2, 100/N=50.0%" in out_zero

    # Case 2: Equal HR with strict margin improvement (> 1e-3 lower) PASSES gate.
    monkeypatch.setattr(
        trace_cli,
        "_eval_overlay_on_sets",
        lambda *_a, overlay=None, **_kw: _make_eval(0.5, 1, 0.20 if overlay is None else 0.15),
    )
    rc_margin = trace_cli.run_cohere_trace_args(parser.parse_args(base_argv))
    out_margin = capsys.readouterr().out
    assert rc_margin == 0
    assert "N=2, 100/N=50.0%" in out_margin
