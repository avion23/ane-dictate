"""Tests for `ane-weights cohere-pipeline verify`, ANE Q8 MAC law auditing, and RSS HWM logging."""

from __future__ import annotations

import hashlib
import json
import struct
from pathlib import Path

import numpy as np
import pytest
from safetensors.numpy import save_file

from ane_weights.cli import main as cli_main
from ane_weights.cohere.baseline import inspect_cohere_checkpoint
from ane_weights.cohere.pipeline import (
    RssStageTracker,
    current_rss_high_water_bytes,
    load_exporter_module,
    record_file_in_bundle_manifest,
    run_cohere_pipeline,
    run_quality_and_bench_gates,
    verify_cohere_bundle,
)
from ane_weights.cohere.spec import (
    COHERE_ENCODER_MIL_LINEAR_SUFFIXES,
    COHERE_SPECIAL_EMBED_OVERRIDE_TOKENS,
    COHERE_SUPPORTED_LANGUAGES,
    CohereConfig,
    PrecisionTier,
    ane_rmsnorm_exponent_gauge,
    cohere_ane_residual_scale,
    resolve_encoder_op_fp8_scales,
    validate_encoder_op_precision_tiers,
)
from ane_weights.safetensors_io import (
    DERIVED_META_KEY,
    SOURCE_SHA_META_KEY,
    STAGE_META_KEY,
    derived_safetensors_metadata,
    read_safetensors_metadata,
    save_safetensors_numpy,
)


def _build_milblob_v2(entries: list[tuple[int, bytes, int]]) -> tuple[bytes, list[int]]:
    """Builds a valid MILBlob v2 binary matching `mil_blob.cpp` and returns `(blob_bytes, record_offsets)`."""
    buf = bytearray(64)
    struct.pack_into("<II", buf, 0, len(entries), 2)
    offsets: list[int] = []
    for dtype, payload, padding_bits in entries:
        off = len(buf)
        offsets.append(off)
        hdr = bytearray(64)
        data_start = off + 64
        struct.pack_into("<IIQQQ", hdr, 0, 0xDEADBEEF, dtype, len(payload), data_start, padding_bits)
        buf.extend(hdr)
        buf.extend(payload)
        rem = len(buf) % 64
        if rem:
            buf.extend(b"\x00" * (64 - rem))
    return bytes(buf), offsets


def _quantize_matrix8(w: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    arr = np.ascontiguousarray(w, dtype=np.float32)
    peaks = np.max(np.abs(arr), axis=1)
    scales = np.where(peaks > 0.0, peaks / np.float32(127.0), np.float32(0.0)).astype(np.float32)
    inv = np.where(peaks > 0.0, np.float32(127.0) / np.maximum(peaks, np.float32(1e-30)), np.float32(0.0))
    q = np.clip(np.rint(arr * inv[:, None]), -127.0, 127.0).astype(np.int8)
    return np.ascontiguousarray(q), np.ascontiguousarray(scales)


def _make_synthetic_cohere_bundle(
    root: Path,
    *,
    precision: str = "q4",
    buckets: tuple[int, ...] = (16,),
    op_tier_overrides: dict[str, PrecisionTier] | None = None,
    fp8_overrides: dict[str, float] | None = None,
    extra_cpu_head_tensors: dict[str, np.ndarray] | None = None,
    corrupt_special_override: bool = False,
    collapse_control_token: str | None = None,
    quantize_dw: bool = False,
    drop_attn_mask: bool = False,
    drop_final_mask: bool = False,
    nan_in_weight_bin: bool = False,
    use_disallowed_producer: str | None = None,
    write_fp8_scales: bool = True,
    omit_swiglu_gauge: bool = False,
    omit_pw2_gauge: bool = False,
) -> Path:
    """Creates a minimal, structurally authentic single-stage synthetic `.mlmodelc` + `cpu_head_v2` bundle on disk."""
    rng = np.random.default_rng(20261211)
    cfg = CohereConfig(
        enc_hidden=16,
        enc_layers=2,
        enc_heads=2,
        enc_ffn=32,
        conv_kernel=5,
        subsampling_channels=16,
        mel_bins=16,
        dec_vocab=64,
        dec_hidden=16,
        dec_layers=1,
        dec_q_heads=4,
        dec_kv_heads=2,
        dec_head_dim=4,
        dec_ffn=32,
        ctc_layer=1,
        ctc_vocab=48,
        wb_layer=1,
        wb_hidden=16,
        wb_kernel=3,
    )
    bundle_dir = root / f"coreml_{precision}"
    bundle_dir.mkdir(parents=True, exist_ok=True)

    # 1. Tokenizer vocab + control IDs + unused <|spltoken*|> tokens.
    required_controls = [
        "\u2581",
        "<|startofcontext|>",
        "<|startoftranscript|>",
        "<|endoftext|>",
        "<|nospeech|>",
        "<|pnc|>",
        "<|nopnc|>",
        "<|clean|>",
        "<|verbatim|>",
        "<|unklang|>",
        *(f"<|{lang}|>" for lang in sorted(COHERE_SUPPORTED_LANGUAGES)),
    ]
    pieces = [f"tok_{i}" for i in range(cfg.dec_vocab)]
    control_ids: dict[str, int] = {}
    for idx, tok in enumerate(required_controls):
        pieces[idx] = tok
        control_ids[tok] = idx
    for i in range(48, 56):
        pieces[i] = f"<|spltoken{i}|>"

    vocab_payload = {
        "model_type": "cohere_asr_v2",
        "enc_hidden": cfg.enc_hidden,
        "enc_layers": cfg.enc_layers,
        "enc_heads": cfg.enc_heads,
        "dec_hidden": cfg.dec_hidden,
        "dec_layers": cfg.dec_layers,
        "dec_q_heads": cfg.dec_q_heads,
        "dec_kv_heads": cfg.dec_kv_heads,
        "dec_head_dim": cfg.dec_head_dim,
        "dec_ffn": cfg.dec_ffn,
        "dec_vocab": cfg.dec_vocab,
        "rms_norm_eps": cfg.rms_norm_eps,
        "rope_theta": cfg.rope_theta,
        "eos_id": control_ids["<|endoftext|>"],
        "nospeech_id": control_ids["<|nospeech|>"],
        "control_ids": control_ids,
        "special_ids": sorted(control_ids.values()),
        "pieces": pieces,
    }
    (bundle_dir / "cohere_vocab.json").write_text(json.dumps(vocab_payload), encoding="utf-8")

    # 2. cpu_head.safetensors v2 (exact allowlist).
    emb = rng.normal(0.0, 0.08, size=(cfg.dec_vocab, cfg.dec_hidden)).astype(np.float32)
    unused_dir = np.ones((cfg.dec_hidden,), dtype=np.float32)
    unused_dir /= np.linalg.norm(unused_dir)
    # Orthogonalize trained controls slightly away from unused centroid, put spltokens on unused_dir.
    for i in range(48, 56):
        emb[i] = unused_dir * 0.04 + rng.normal(0.0, 0.002, size=(cfg.dec_hidden,)).astype(np.float32)
    for tid in control_ids.values():
        v = rng.normal(0.0, 0.1, size=(cfg.dec_hidden,)).astype(np.float32)
        v -= np.dot(v, unused_dir) * unused_dir
        v = v / np.linalg.norm(v) * 0.35
        emb[tid] = v
    if collapse_control_token is not None:
        emb[control_ids[collapse_control_token]] *= 0.01

    cpu_tensors: dict[str, np.ndarray] = {
        "mel.filters": np.ones((16, 17), dtype=np.float32),
        "mel.window": np.ones((32,), dtype=np.float32),
        "sub.conv0.w": np.ones((16, 1, 3, 3), dtype=np.float32),
        "sub.conv0.b": np.zeros((16,), dtype=np.float32),
        "sub.dw1.w": np.ones((16, 1, 3, 3), dtype=np.float32),
        "sub.dw1.b": np.zeros((16,), dtype=np.float32),
        "sub.pw1.w": np.ones((16, 16), dtype=np.float16),
        "sub.pw1.b": np.zeros((16,), dtype=np.float32),
        "sub.dw2.w": np.ones((16, 1, 3, 3), dtype=np.float32),
        "sub.dw2.b": np.zeros((16,), dtype=np.float32),
        "sub.pw2.w": np.ones((16, 16), dtype=np.float16),
        "sub.pw2.b": np.zeros((16,), dtype=np.float32),
        "sub.out.w": np.ones((16, 16), dtype=np.float16),
        "sub.out.b": np.zeros((16,), dtype=np.float32),
        "dec.final_norm": np.ones((16,), dtype=np.float32),
    }

    def put_m8(base: str, mat: np.ndarray) -> None:
        q, sc = _quantize_matrix8(mat)
        cpu_tensors[base + ".q"] = q
        cpu_tensors[base + ".scale"] = sc

    put_m8("dec.lm_head", emb)
    override_ids = sorted({control_ids[tok] for tok in COHERE_SPECIAL_EMBED_OVERRIDE_TOKENS})
    override_vecs = emb[override_ids].astype(np.float32).copy()
    if corrupt_special_override:
        override_vecs[0] += 5.0
    cpu_tensors["dec.embed_special.ids"] = np.ascontiguousarray(np.array(override_ids, dtype=np.uint16))
    cpu_tensors["dec.embed_special.vecs"] = np.ascontiguousarray(override_vecs)

    p = "dec.0."
    cpu_tensors[p + "self_norm"] = np.ones((16,), dtype=np.float32)
    put_m8(p + "self.qkv", rng.normal(0, 0.1, (32, 16)).astype(np.float32))
    put_m8(p + "self.o", rng.normal(0, 0.1, (16, 16)).astype(np.float32))
    cpu_tensors[p + "self.qn"] = np.ones((4,), dtype=np.float32)
    cpu_tensors[p + "self.kn"] = np.ones((4,), dtype=np.float32)
    cpu_tensors[p + "cross_norm"] = np.ones((16,), dtype=np.float32)
    put_m8(p + "cross.q", rng.normal(0, 0.1, (16, 16)).astype(np.float32))
    put_m8(p + "cross.kv", rng.normal(0, 0.1, (32, 16)).astype(np.float32))
    put_m8(p + "cross.o", rng.normal(0, 0.1, (16, 16)).astype(np.float32))
    cpu_tensors[p + "cross.qn"] = np.ones((4,), dtype=np.float32)
    cpu_tensors[p + "cross.kn"] = np.ones((4,), dtype=np.float32)
    cpu_tensors[p + "ffn_norm"] = np.ones((16,), dtype=np.float32)
    put_m8(p + "ffn.gu", rng.normal(0, 0.1, (64, 16)).astype(np.float32))
    put_m8(p + "ffn.down", rng.normal(0, 0.1, (16, 32)).astype(np.float32))
    if extra_cpu_head_tensors:
        cpu_tensors.update(extra_cpu_head_tensors)

    res_scale = cohere_ane_residual_scale(cfg)
    save_file(
        cpu_tensors,
        str(bundle_dir / "cpu_head.safetensors"),
        metadata={
            "model_family": "cohere_asr_v2",
            "schema_version": "cohere_cpu_head_v2",
            "quant_format": "matrix8_i8_f32",
            "ane_residual_scale": str(res_scale),
        },
    )

    # 3. fp8_scales.safetensors in parent directory.
    if write_fp8_scales:
        fp8_tensors: dict[str, np.ndarray] = {}
        for l_idx in range(cfg.enc_layers):
            for base in (
                "feed_forward1.gate_proj",
                "feed_forward1.up_proj",
                "feed_forward1.down_proj",
                "self_attn.qkv_proj",
                "self_attn.o_proj",
                "conv.pointwise_conv1",
                "conv.pointwise_conv2",
                "feed_forward2.gate_proj",
                "feed_forward2.up_proj",
                "feed_forward2.down_proj",
            ):
                k = f"{l_idx}.{base}"
                val = 12.0 if fp8_overrides is None else fp8_overrides.get(k, 12.0)
                fp8_tensors[k] = np.array([val], dtype=np.float32)
        save_file(fp8_tensors, str(root / "fp8_scales.safetensors"))

    # 4. Synthetic `.mlmodelc` per bucket with real MILBlob v2 + model.mil.
    _, lifted_eps = ane_rmsnorm_exponent_gauge(cfg.rms_norm_eps, res_scale)
    eps_hex = float(np.float16(max(lifted_eps, 9.536743e-7))).hex()
    default_tier = PrecisionTier.W4_LUT if precision == "q4" else PrecisionTier.Q8_CHANNEL
    overrides = op_tier_overrides or {}

    for cap in buckets:
        enc_dir = bundle_dir / f"encoder_t{cap}.mlmodelc"
        (enc_dir / "weights").mkdir(parents=True, exist_ok=True)
        (enc_dir / "coremldata.bin").write_bytes(b"coreml")
        (enc_dir / "metadata.json").write_text("{}", encoding="utf-8")

        gamma_f16 = np.ones((1, 16, 1, 1), dtype=np.float16)
        if nan_in_weight_bin:
            gamma_f16[0, 0, 0, 0] = np.float16(np.nan)
        w_f16 = np.ones((16, 16, 1, 1), dtype=np.float16)
        w_i8 = np.ones((16, 16, 1, 1), dtype=np.int8)
        s_f16 = np.ones((16, 1, 1, 1), dtype=np.float16)
        idx_u4 = np.zeros((16 * 16 // 2,), dtype=np.uint8)
        lut_f16 = np.ones((1, 1, 1, 1, 16, 1), dtype=np.float16)
        dw_f16 = np.ones((16, 1, 1, 5), dtype=np.float16)
        blob_bytes, offs = _build_milblob_v2(
            [
                (1, gamma_f16.tobytes(), 0),  # 0: gamma fp16
                (1, w_f16.tobytes(), 0),      # 1: linear fp16
                (4, w_i8.tobytes(), 0),       # 2: linear int8
                (1, s_f16.tobytes(), 0),      # 3: linear q8 scale fp16
                (11, idx_u4.tobytes(), 0),    # 4: linear uint4 indices
                (1, lut_f16.tobytes(), 0),    # 5: linear lut fp16
                (1, dw_f16.tobytes(), 0),     # 6: dw fp16
            ]
        )
        (enc_dir / "weights" / "weight.bin").write_bytes(blob_bytes)

        bf = "@model_path/weights/weight.bin"
        lines = [
            "program(1.3)",
            "{",
            f"    func main<ios18>(tensor<fp16, [1, 1, 1, {cap}]> attn_mask, "
            f"tensor<fp16, [1, 1, 1, {cap}]> valid_mask, tensor<fp16, [1, 16, 1, {cap}]> x) {{",
        ]

        def emit_rmsnorm(
            prefix: str,
            in_var: str,
            *,
            out_lines: list[str] = lines,
            t_cap: int = cap,
            blob_file: str = bf,
            gamma_off: int = offs[0],
        ) -> None:
            out_lines.append(
                f"        tensor<fp16, [1, 16, 1, {t_cap}]> {prefix}_x2 = "
                f'mul(x = {in_var}, y = {in_var})[name = string("{prefix}_x2")];'
            )
            out_lines.append(
                f'        fp16 {prefix}_eps_y = const()[name = string("{prefix}_eps_y"), val = fp16({eps_hex})];'
            )
            out_lines.append(
                f"        tensor<fp16, [1, 1, 1, {t_cap}]> {prefix}_eps = "
                f'add(x = {prefix}_x2, y = {prefix}_eps_y)[name = string("{prefix}_eps")];'
            )
            out_lines.append(
                f'        tensor<fp16, [1, 16, 1, 1]> {prefix}_g = const()[name = string("{prefix}_g"), '
                f'val = tensor<fp16, [1, 16, 1, 1]>(BLOBFILE(path = string("{blob_file}"), '
                f"offset = uint64({gamma_off})))];"
            )
            out_lines.append(
                f"        tensor<fp16, [1, 16, 1, {t_cap}]> {prefix}_out = "
                f'mul(x = {in_var}, y = {prefix}_g)[name = string("{prefix}_out")];'
            )

        for l_idx in range(cfg.enc_layers):
            for site in ("n1", "na", "nc", "n2"):
                emit_rmsnorm(f"l{l_idx}_{site}", "x")
            if quantize_dw and l_idx == 0:
                lines.append(
                    f"        tensor<fp16, [16, 1, 1, 5]> l{l_idx}_dw_w = constexpr_blockwise_shift_scale("
                    f"data = tensor<int8, [16, 16, 1, 1]>"
                    f'(BLOBFILE(path = string("{bf}"), offset = uint64({offs[2]}))), '
                    f"scale = tensor<fp16, [16, 1, 1, 1]>"
                    f'(BLOBFILE(path = string("{bf}"), offset = uint64({offs[3]}))))'
                    f'[name = string("l{l_idx}_dw_w")];'
                )
            else:
                lines.append(
                    f'        tensor<fp16, [16, 1, 1, 5]> l{l_idx}_dw_w = const()[name = string("l{l_idx}_dw_w"), '
                    f'val = tensor<fp16, [16, 1, 1, 5]>(BLOBFILE(path = string("{bf}"), offset = uint64({offs[6]})))];'
                )
            lines.append(
                f"        tensor<fp16, [1, 16, 1, {cap}]> l{l_idx}_dw = "
                f'conv(weight = l{l_idx}_dw_w, x = x)[name = string("l{l_idx}_dw")];'
            )

            for suffix in COHERE_ENCODER_MIL_LINEAR_SUFFIXES:
                op_name = f"l{l_idx}_{suffix}"
                tier = overrides.get(op_name, default_tier)
                if use_disallowed_producer == op_name:
                    lines.append(
                        f"        tensor<fp16, [16, 16, 1, 1]> {op_name}_w = constexpr_affine_dequantize("
                        f"quantized_data = tensor<int8, [16, 16, 1, 1]>"
                        f'(BLOBFILE(path = string("{bf}"), offset = uint64({offs[2]}))), '
                        f"scale = tensor<fp16, [16, 1, 1, 1]>"
                        f'(BLOBFILE(path = string("{bf}"), offset = uint64({offs[3]}))))'
                        f'[name = string("{op_name}_w")];'
                    )
                elif tier is PrecisionTier.FP16:
                    lines.append(
                        f'        tensor<fp16, [16, 16, 1, 1]> {op_name}_w = const()[name = string("{op_name}_w"), '
                        f"val = tensor<fp16, [16, 16, 1, 1]>"
                        f'(BLOBFILE(path = string("{bf}"), offset = uint64({offs[1]})))];'
                    )
                elif tier is PrecisionTier.Q8_CHANNEL:
                    lines.append(
                        f"        tensor<fp16, [16, 16, 1, 1]> {op_name}_w = constexpr_blockwise_shift_scale("
                        f"data = tensor<int8, [16, 16, 1, 1]>"
                        f'(BLOBFILE(path = string("{bf}"), offset = uint64({offs[2]}))), '
                        f"scale = tensor<fp16, [16, 1, 1, 1]>"
                        f'(BLOBFILE(path = string("{bf}"), offset = uint64({offs[3]}))))'
                        f'[name = string("{op_name}_w")];'
                    )
                else:
                    lines.append(
                        f"        tensor<fp16, [16, 16, 1, 1]> {op_name}_w = constexpr_lut_to_dense("
                        f"indices = tensor<uint4, [16, 16, 1, 1]>"
                        f'(BLOBFILE(path = string("{bf}"), offset = uint64({offs[4]}))), '
                        f"lut = tensor<fp16, [1, 1, 1, 1, 16, 1]>"
                        f'(BLOBFILE(path = string("{bf}"), offset = uint64({offs[5]}))))'
                        f'[name = string("{op_name}_w")];'
                    )
                if not omit_swiglu_gauge and suffix in ("ff1_down", "ff2_down"):
                    ff_tag = "ff1" if suffix == "ff1_down" else "ff2"
                    lines.append(
                        f'        fp16 l{l_idx}_{ff_tag}_u_gauge_y = '
                        f'const()[name = string("l{l_idx}_{ff_tag}_u_gauge_y"), val = fp16(0.0625)];'
                    )
                    lines.append(
                        f"        tensor<fp16, [1, 16, 1, {cap}]> l{l_idx}_{ff_tag}_u_gauge = "
                        f"mul(x = x, y = l{l_idx}_{ff_tag}_u_gauge_y)"
                        f'[name = string("l{l_idx}_{ff_tag}_u_gauge")];'
                    )
                    lines.append(
                        f"        tensor<fp16, [1, 16, 1, {cap}]> l{l_idx}_{ff_tag}_mid = "
                        f"mul(x = x, y = l{l_idx}_{ff_tag}_u_gauge)"
                        f'[name = string("l{l_idx}_{ff_tag}_mid")];'
                    )
                    conv_in_var = f"l{l_idx}_{ff_tag}_mid"
                elif not omit_pw2_gauge and suffix == "pw2":
                    lines.append(
                        f"        tensor<fp16, [1, 16, 1, {cap}]> l{l_idx}_pw2_silu = "
                        f'silu(x = l{l_idx}_dw)[name = string("l{l_idx}_pw2_silu")];'
                    )
                    lines.append(
                        f'        fp16 l{l_idx}_pw2_gauge_y = '
                        f'const()[name = string("l{l_idx}_pw2_gauge_y"), val = fp16(0.25)];'
                    )
                    lines.append(
                        f"        tensor<fp16, [1, 16, 1, {cap}]> l{l_idx}_pw2_gauge = "
                        f"mul(x = l{l_idx}_pw2_silu, y = l{l_idx}_pw2_gauge_y)"
                        f'[name = string("l{l_idx}_pw2_gauge")];'
                    )
                    conv_in_var = f"l{l_idx}_pw2_gauge"
                else:
                    conv_in_var = "x"
                lines.append(
                    f"        tensor<fp16, [1, 16, 1, {cap}]> {op_name} = "
                    f'conv(weight = {op_name}_w, x = {conv_in_var})[name = string("{op_name}")];'
                )

            mask_var = "x" if (drop_attn_mask and l_idx == 0) else "attn_mask"
            lines.append(
                f"        tensor<fp16, [1, 2, {cap}, {cap}]> l{l_idx}_scores = "
                f'add(x = x, y = {mask_var})[name = string("l{l_idx}_scores")];'
            )
            lines.append(
                f"        tensor<fp16, [1, 2, {cap}, {cap}]> l{l_idx}_probs = "
                f'softmax(x = l{l_idx}_scores)[name = string("l{l_idx}_probs")];'
            )

        emit_rmsnorm("enc_final_norm", "x")
        if not drop_final_mask:
            lines.append(
                f"        tensor<fp16, [1, 16, 1, {cap}]> enc_final_masked = "
                f'mul(x = enc_final_norm_out, y = valid_mask)[name = string("enc_final_masked")];'
            )
        lines.append(
            f"        tensor<fp16, [1, 16, 1, {cap}]> enc_final = "
            f'identity(x = enc_final_masked)[name = string("enc_final")];'
        )
        lines.append("    } -> (enc_final);")
        lines.append("}")
        (enc_dir / "model.mil").write_text("\n".join(lines) + "\n", encoding="utf-8")

    # 5. bundle_manifest.json with exact sha256s.
    manifest_files: dict[str, dict[str, object]] = {}
    for fp in sorted(p for p in bundle_dir.rglob("*") if p.is_file() and p.name != "bundle_manifest.json"):
        rel = fp.relative_to(bundle_dir).as_posix()
        manifest_files[rel] = {"bytes": fp.stat().st_size, "sha256": hashlib.sha256(fp.read_bytes()).hexdigest()}
    manifest = {
        "schema_version": 1,
        "model_family": "cohere",
        "model_type": "cohere_asr_v2",
        "precision": precision,
        "encoder_layout": "dual_bucket" if len(buckets) > 1 else "single_bucket",
        "stages": 1,
        "buckets": list(buckets),
        "head_file": "cpu_head.safetensors",
        "vocab_file": "cohere_vocab.json",
        "files": manifest_files,
    }
    (bundle_dir / "bundle_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return bundle_dir


def test_cohere_spec_fp8_resolution_and_mac_law_enforcement() -> None:
    cfg = CohereConfig.cohere_2b()
    op_fp8 = resolve_encoder_op_fp8_scales(
        cfg,
        {"5.feed_forward1.down_proj": 1500.0, "6.feed_forward2.down_proj": 250.0, "0.conv.pointwise_conv1": 12.0},
    )
    assert op_fp8 == {"l5_ff1_down": 1500.0, "l6_ff2_down": 250.0, "l0_pw1": 12.0}

    # Valid Q4: fp8>=1000 in FP16, 150<=fp8<1000 in W4_LUT, fp8<150 in Q8_CHANNEL.
    ok_q4 = validate_encoder_op_precision_tiers(
        {"l5_ff1_down": PrecisionTier.FP16, "l6_ff2_down": PrecisionTier.W4_LUT, "l0_pw1": PrecisionTier.Q8_CHANNEL},
        op_fp8,
        precision="q4",
    )
    assert ok_q4["max_q8_fp8_scale"] == pytest.approx(12.0)

    # Violation 1: Q8_CHANNEL on fp8 >= 150 fails loudly.
    with pytest.raises(ValueError, match="ANE Q8 MAC law VIOLATED"):
        validate_encoder_op_precision_tiers(
            {
                "l5_ff1_down": PrecisionTier.FP16,
                "l6_ff2_down": PrecisionTier.Q8_CHANNEL,
                "l0_pw1": PrecisionTier.W4_LUT,
            },
            op_fp8,
            precision="q4",
        )

    # Violation 2: W4_LUT on fp8 >= 1000 fails loudly.
    with pytest.raises(ValueError, match="ANE FP16 massive-activation law VIOLATED"):
        validate_encoder_op_precision_tiers(
            {
                "l5_ff1_down": PrecisionTier.W4_LUT,
                "l6_ff2_down": PrecisionTier.W4_LUT,
                "l0_pw1": PrecisionTier.Q8_CHANNEL,
            },
            op_fp8,
            precision="q4",
        )

    # Violation 3: q8 bundle with W4_LUT op fails loudly.
    with pytest.raises(ValueError, match="W4_LUT"):
        validate_encoder_op_precision_tiers(
            {"l5_ff1_down": PrecisionTier.FP16, "l6_ff2_down": PrecisionTier.FP16, "l0_pw1": PrecisionTier.W4_LUT},
            op_fp8,
            precision="q8",
        )


def test_verify_cohere_bundle_pass_cli_and_rss_hwm(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    bundle = _make_synthetic_cohere_bundle(
        tmp_path,
        precision="q4",
        buckets=(16, 32),
        fp8_overrides={"0.feed_forward1.down_proj": 1800.0, "1.feed_forward2.down_proj": 320.0},
        op_tier_overrides={"l0_ff1_down": PrecisionTier.FP16, "l0_pw2": PrecisionTier.Q8_CHANNEL},
    )
    out_json = tmp_path / "verify_report.json"
    rc = cli_main(["cohere-pipeline", "verify", "--bundle", str(bundle), "--verify-sha256", "--json", str(out_json)])
    assert rc == 0
    captured = capsys.readouterr().out
    assert "[cohere-pipeline:verify][rss] stage=done" in captured
    assert "[cohere-pipeline verify] PASS" in captured

    rep = json.loads(out_json.read_text(encoding="utf-8"))
    assert rep["schema"] == "cohere_bundle_verify_v1"
    assert rep["passed"] is True
    assert rep["precision"] == "q4"
    assert rep["buckets"] == [16, 32]
    assert rep["mac_law"]["tier_counts"] == {
        "w1_lut": 0,
        "w2_lut": 0,
        "w3_lut": 0,
        "w4_lut": 14,
        "w4_linear": 0,
        "q8_channel": 1,
        "fp16": 1,
    }
    assert rep["mac_law"]["max_q8_fp8_scale"] == pytest.approx(12.0)
    assert rep["manifest"]["sha256_verified"] == rep["manifest"]["file_count"]
    assert [s["stage"] for s in rep["rss_hwm"]["stages"]] == [
        "start",
        "cpu_head_v2_verified",
        "mlmodelc_verified",
        "done",
    ]
    assert rep["rss_hwm"]["peak_rss_bytes"] > 0

    # Q8 bundle happy path (all fp8>=150 ops in FP16, rest in Q8).
    b_q8 = _make_synthetic_cohere_bundle(
        tmp_path / "q8_case",
        precision="q8",
        buckets=(16,),
        fp8_overrides={"0.feed_forward1.down_proj": 200.0, "1.feed_forward2.down_proj": 2000.0},
        op_tier_overrides={"l0_ff1_down": PrecisionTier.FP16, "l1_ff2_down": PrecisionTier.FP16},
    )
    rep_q8 = verify_cohere_bundle(b_q8, verify_sha256=True)
    assert rep_q8["passed"] is True and rep_q8["mac_law"]["tier_counts"] == {
        "w1_lut": 0,
        "w2_lut": 0,
        "w3_lut": 0,
        "w4_lut": 0,
        "w4_linear": 0,
        "q8_channel": 14,
        "fp16": 2,
    }


def test_verify_cohere_bundle_catches_every_eternal_law_violation(tmp_path: Path) -> None:
    # 1. ANE Q8 fp8 >= 150 MAC law violation in Q8 bundle.
    b_mac = _make_synthetic_cohere_bundle(
        tmp_path / "bad_q8_mac",
        precision="q8",
        fp8_overrides={"0.feed_forward1.down_proj": 250.0},
    )
    with pytest.raises(ValueError, match="ANE Q8 MAC law VIOLATED"):
        verify_cohere_bundle(b_mac)

    # 2. Missing fp8_scales.safetensors fails loudly unless explicitly opted out.
    b_nofp8 = _make_synthetic_cohere_bundle(tmp_path / "no_fp8", precision="q4", write_fp8_scales=False)
    with pytest.raises(FileNotFoundError, match="fp8_scales.safetensors"):
        verify_cohere_bundle(b_nofp8)
    assert verify_cohere_bundle(b_nofp8, allow_missing_fp8_scales=True)["passed"] is True

    # 3. Dead/extra tensor in cpu_head.safetensors fails allowlist gate.
    b_extra = _make_synthetic_cohere_bundle(
        tmp_path / "bad_allowlist",
        precision="q4",
        extra_cpu_head_tensors={"aux_ctc.dead_weight": np.zeros((4,), dtype=np.float32)},
    )
    with pytest.raises(ValueError, match="cpu_head_v2 allowlist FAILED"):
        verify_cohere_bundle(b_extra)

    # 4. Collapsed control token fails vitality gate directly from cpu_head.safetensors.
    b_vit = _make_synthetic_cohere_bundle(tmp_path / "bad_vitality", precision="q4", collapse_control_token="<|pnc|>")
    with pytest.raises(ValueError, match="Untrained/collapsed"):
        verify_cohere_bundle(b_vit)

    # 5. Corrupted dec.embed_special.vecs fails Matrix8 consistency check.
    b_sp = _make_synthetic_cohere_bundle(tmp_path / "bad_special", precision="q4", corrupt_special_override=True)
    with pytest.raises(ValueError, match="dec.embed_special.vecs"):
        verify_cohere_bundle(b_sp)

    # 6. Disallowed weight producer (CPU fallback op) fails loudly.
    b_prod = _make_synthetic_cohere_bundle(
        tmp_path / "bad_prod", precision="q4", use_disallowed_producer="l0_ff1_gu"
    )
    with pytest.raises(ValueError, match="disallowed weight producer"):
        verify_cohere_bundle(b_prod)

    # 7. Quantized depthwise conv fails loudly.
    b_dw = _make_synthetic_cohere_bundle(tmp_path / "bad_dw", precision="q4", quantize_dw=True)
    with pytest.raises(ValueError, match="l0_dw weight must be FP16 const"):
        verify_cohere_bundle(b_dw)

    # 8. NaN inside weights/weight.bin fails MILBlob v2 finiteness check.
    b_nan = _make_synthetic_cohere_bundle(tmp_path / "bad_nan", precision="q4", nan_in_weight_bin=True)
    with pytest.raises(ValueError, match="non-finite FP16"):
        verify_cohere_bundle(b_nan)

    # 9. Missing attn_mask or final valid_mask fails loudly.
    b_am = _make_synthetic_cohere_bundle(tmp_path / "bad_am", precision="q4", drop_attn_mask=True)
    with pytest.raises(ValueError, match="does not add attn_mask"):
        verify_cohere_bundle(b_am)
    b_fm = _make_synthetic_cohere_bundle(tmp_path / "bad_fm", precision="q4", drop_final_mask=True)
    with pytest.raises(ValueError, match="enc_final_masked"):
        verify_cohere_bundle(b_fm)

    # 10. Tampered file fails bundle_manifest.json SHA-256 verification.
    b_sha = _make_synthetic_cohere_bundle(tmp_path / "bad_sha", precision="q4")
    (b_sha / "encoder_t16.mlmodelc" / "metadata.json").write_text("  ", encoding="utf-8")
    with pytest.raises(ValueError, match="sha256 mismatch"):
        verify_cohere_bundle(b_sha, verify_sha256=True)

    # 11. Missing bundle_manifest.json fails closed by default (even when verify_sha256=False);
    #     explicit require_manifest=False opts out only when verify_sha256=False.
    b_noman = _make_synthetic_cohere_bundle(tmp_path / "no_manifest", precision="q4")
    (b_noman / "bundle_manifest.json").unlink()
    with pytest.raises(FileNotFoundError, match="missing bundle_manifest.json"):
        verify_cohere_bundle(b_noman, verify_sha256=True)
    with pytest.raises(FileNotFoundError, match="missing bundle_manifest.json"):
        verify_cohere_bundle(b_noman, verify_sha256=False)
    assert verify_cohere_bundle(b_noman, verify_sha256=False, require_manifest=False)["manifest"] == {"present": False}

    # 12. Manifest rejects path traversal, invalid sha256 hex, symlinks, bool fields, duplicate keys & untracked files.
    b_sec = _make_synthetic_cohere_bundle(tmp_path / "bad_sec", precision="q4")
    man_path = b_sec / "bundle_manifest.json"
    orig_man_text = man_path.read_text(encoding="utf-8")
    orig_man = json.loads(orig_man_text)

    # Untracked file on disk rejected.
    stray = b_sec / "unexpected.bin"
    stray.write_bytes(b"x")
    with pytest.raises(ValueError, match="untracked files"):
        verify_cohere_bundle(b_sec)
    stray.unlink()

    # Unsafe relative path rejected.
    bad_path_man = json.loads(orig_man_text)
    bad_path_man["files"]["../escape.bin"] = {"bytes": 4, "sha256": "a" * 64}
    man_path.write_text(json.dumps(bad_path_man), encoding="utf-8")
    with pytest.raises(ValueError, match="unsafe relative path"):
        verify_cohere_bundle(b_sec)

    # Invalid sha256 hex rejected even when verify_sha256=False.
    bad_hex_man = json.loads(orig_man_text)
    bad_hex_man["files"]["cohere_vocab.json"]["sha256"] = "A" * 64
    man_path.write_text(json.dumps(bad_hex_man), encoding="utf-8")
    with pytest.raises(ValueError, match="invalid sha256"):
        verify_cohere_bundle(b_sec, verify_sha256=False)

    # Bool schema_version rejected.
    bad_bool_man = json.loads(orig_man_text)
    bad_bool_man["schema_version"] = True
    man_path.write_text(json.dumps(bad_bool_man), encoding="utf-8")
    with pytest.raises(ValueError, match="schema_version"):
        verify_cohere_bundle(b_sec)

    # Duplicate JSON key rejected.
    man_path.write_text(
        orig_man_text.replace('"schema_version": 1,', '"schema_version": 2,\n  "schema_version": 1,', 1),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="duplicate JSON key"):
        verify_cohere_bundle(b_sec)
    man_path.write_text(orig_man_text, encoding="utf-8")

    # Symlink file in bundle rejected.
    outside = tmp_path / "outside_meta.json"
    outside.write_text("{}", encoding="utf-8")
    meta_file = b_sec / "encoder_t16.mlmodelc" / "metadata.json"
    meta_file.unlink()
    meta_file.symlink_to(outside)
    with pytest.raises(ValueError, match="symlink"):
        verify_cohere_bundle(b_sec)
    meta_file.unlink()
    meta_file.write_text("{}", encoding="utf-8")
    assert orig_man["schema_version"] == 1


def test_cohere_pipeline_dry_run_logs_rss_hwm_and_cli_requires_model(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert current_rss_high_water_bytes() > 0
    tracker = RssStageTracker(tag="test", log=False)
    m1 = tracker.mark("s1")
    m2 = tracker.mark("s2")
    assert m2["ru_maxrss_bytes"] >= m1["ru_maxrss_bytes"] > 0

    with pytest.raises(ValueError, match="--model is required"):
        cli_main(["cohere-pipeline"])

    # Minimal dry-run stock directory to prove `run_cohere_pipeline` logs RSS HWM per stage.
    rng = np.random.default_rng(11)
    model_dir = tmp_path / "stock_model"
    model_dir.mkdir()
    hf_cfg = {
        "model_type": "cohere_asr_v2",
        "encoder_config": {
            "hidden_size": 16,
            "num_hidden_layers": 2,
            "num_attention_heads": 2,
            "intermediate_size": 32,
            "conv_kernel_size": 5,
            "subsampling_factor": 8,
            "subsampling_conv_channels": 16,
            "num_mel_bins": 16,
            "rms_norm_eps": 2.44140625e-10,
            "rope_parameters": {"rope_theta": 10000.0},
        },
        "decoder_config": {
            "vocab_size": 64,
            "hidden_size": 16,
            "num_hidden_layers": 1,
            "num_attention_heads": 2,
            "num_key_value_heads": 2,
            "head_dim": 8,
            "intermediate_size": 32,
        },
        "alignment_head_config": {
            "word_timestamp_layer": 1,
            "vocab_size": 48,
            "word_boundary_layer": 1,
            "hidden_size": 16,
            "kernel_size": 3,
            "word_boundary_dilations": [1, 2, 4, 8],
        },
    }
    (model_dir / "config.json").write_text(json.dumps(hf_cfg), encoding="utf-8")
    required_controls = [
        "\u2581",
        "<|startofcontext|>",
        "<|startoftranscript|>",
        "<|endoftext|>",
        "<|nospeech|>",
        "<|pnc|>",
        "<|nopnc|>",
        "<|clean|>",
        "<|verbatim|>",
        "<|unklang|>",
        *(f"<|{lang}|>" for lang in sorted(COHERE_SUPPORTED_LANGUAGES)),
    ]
    vocab = {f"tok_{i}": i for i in range(64)}
    for idx, tok in enumerate(required_controls):
        vocab.pop(f"tok_{idx}")
        vocab[tok] = idx
    for i in range(48, 56):
        vocab.pop(f"tok_{i}")
        vocab[f"<|spltoken{i}|>"] = i
    (model_dir / "tokenizer.json").write_text(
        json.dumps({"model": {"vocab": vocab}, "added_tokens": []}), encoding="utf-8"
    )

    emb = rng.normal(0.0, 0.08, size=(64, 16)).astype(np.float32)
    unused_dir = np.ones((16,), dtype=np.float32) / 4.0
    for i in range(48, 56):
        emb[i] = unused_dir * 0.04
    for idx in range(len(required_controls)):
        v = rng.normal(0.0, 0.1, size=(16,)).astype(np.float32)
        v -= np.dot(v, unused_dir) * unused_dir
        emb[idx] = v / np.linalg.norm(v) * 0.35
    weights = {"transf_decoder._decoder.embedding.token_embedding.weight": emb}
    save_safetensors_numpy(model_dir / "model.stock.safetensors", weights, metadata={"residual_stream_scale": "64"})

    # Missing fp8_scales.safetensors fails loudly unless explicitly opted in.
    with pytest.raises(FileNotFoundError, match="fp8_scales.safetensors"):
        run_cohere_pipeline(model_dir, dry_run=True)

    # Orphan baseline flags without matching gate binaries fail loudly.
    with pytest.raises(ValueError, match="--baseline-quality-json requires --eval-stream"):
        run_cohere_pipeline(model_dir, dry_run=True, baseline_quality_json=tmp_path / "base_q.json")
    with pytest.raises(ValueError, match="--baseline-bench-json requires --bench-bin"):
        run_cohere_pipeline(model_dir, dry_run=True, baseline_bench_json=tmp_path / "base_b.json")

    rep = run_cohere_pipeline(model_dir, dry_run=True, allow_missing_fp8_scales=True)
    out = capsys.readouterr().out
    assert rep["passed"] is True
    assert [s["stage"] for s in rep["rss_hwm"]["stages"]] == ["start", "stock_verified", "weight_audit"]
    assert "[cohere-pipeline][rss] stage=weight_audit" in out

    # CLI --allow-missing-fp8-scales flag propagates cleanly.
    assert cli_main(["cohere-pipeline", "--model", str(model_dir), "--dry-run", "--allow-missing-fp8-scales"]) == 0


def test_cohere_quality_gate_reads_summary_and_requires_matching_config(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import subprocess

    from ane_weights import asr_metrics as am

    items = [
        am.score_row(
            {"id": f"c{i}", "category": "clean", "wav": f"/t/{i}.wav", "ref": "hello world today"},
            {
                "wav": f"/t/{i}.wav",
                "text": "hello world today",
                "eval_count": 1,
                "encoder_ms": 5.0,
                "total_ms": 8.0,
                "audio_s": 1.0,
                "duty_pct": 0.5,
            },
        )
        for i in range(4)
    ]
    cand_summary = am.summarize(items)

    def _fake_run(cmd: list[str], **_kwargs: object) -> subprocess.CompletedProcess[str]:
        out_path = Path(cmd[cmd.index("--json") + 1])
        out_path.parent.mkdir(parents=True, exist_ok=True)
        cfg = cmd[cmd.index("--configs") + 1]
        out_path.write_text(json.dumps({cfg: cand_summary}), encoding="utf-8")
        return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

    monkeypatch.setattr(subprocess, "run", _fake_run)

    # Matching config key populates real summary (not None, no bulky items list) and passes compare.
    base_ok = tmp_path / "base_batch.json"
    base_ok.write_text(json.dumps({"cohere-coreml:q4:batch": cand_summary}), encoding="utf-8")
    passed, report = run_quality_and_bench_gates(
        staging_model_root=tmp_path,
        precision="q4",
        eval_stream_bin=tmp_path / "eval-stream",
        bench_bin=None,
        baseline_quality_json=base_ok,
        baseline_bench_json=None,
        lang="en",
        snr_sweep=False,
        eval_mode="batch",
        artifacts_dir=tmp_path / "art_ok",
    )
    assert passed is True
    assert report["quality"]["summary"] is not None
    assert "items" not in report["quality"]["summary"]
    assert report["quality"]["summary"]["normalized_speech_wer_pct"] == 0.0
    assert report["compare"]["passed"] is True

    # Mismatched config key (:live baseline vs :batch candidate) fails loudly instead of silently falling back.
    base_live = tmp_path / "base_live.json"
    base_live.write_text(json.dumps({"cohere-coreml:q4:live": cand_summary}), encoding="utf-8")
    with pytest.raises(KeyError, match="cohere-coreml:q4:batch"):
        run_quality_and_bench_gates(
            staging_model_root=tmp_path,
            precision="q4",
            eval_stream_bin=tmp_path / "eval-stream",
            bench_bin=None,
            baseline_quality_json=base_live,
            baseline_bench_json=None,
            lang="en",
            snr_sweep=False,
            eval_mode="batch",
            artifacts_dir=tmp_path / "art_mismatch",
        )


def _write_mixed_dtype_safetensors(
    path: Path,
    entries: list[tuple[str, str, tuple[int, ...], bytes]],
    metadata: dict[str, str] | None = None,
) -> None:
    """Writes a safetensors file supporting F32, F16, BF16, and I64 raw payloads."""
    header: dict[str, object] = {}
    if metadata:
        header["__metadata__"] = dict(metadata)
    payload = bytearray()
    for name, dtype, shape, raw in entries:
        start = len(payload)
        payload.extend(raw)
        header[name] = {"dtype": dtype, "shape": list(shape), "data_offsets": [start, len(payload)]}
    hdr_bytes = json.dumps(header, separators=(",", ":")).encode("utf-8")
    path.write_bytes(struct.pack("<Q", len(hdr_bytes)) + hdr_bytes + bytes(payload))


def _f32_to_bf16_bytes(arr: np.ndarray) -> bytes:
    u32 = np.ascontiguousarray(arr, dtype=np.float32).view(np.uint32)
    return (u32 >> 16).astype("<u2").tobytes()


def test_cohere_pipeline_streams_checkpoint_without_full_load_and_handles_bf16(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import tracemalloc

    from ane_weights.cohere import pipeline as cohere_pipeline

    rng = np.random.default_rng(20261211)
    model_dir = tmp_path / "stream_model"
    model_dir.mkdir()
    hf_cfg = {
        "model_type": "cohere_asr_v2",
        "encoder_config": {
            "hidden_size": 16,
            "num_hidden_layers": 2,
            "num_attention_heads": 2,
            "intermediate_size": 32,
            "conv_kernel_size": 5,
            "subsampling_factor": 8,
            "subsampling_conv_channels": 16,
            "num_mel_bins": 16,
            "rms_norm_eps": 2.44140625e-10,
            "rope_parameters": {"rope_theta": 10000.0},
        },
        "decoder_config": {
            "vocab_size": 64,
            "hidden_size": 16,
            "num_hidden_layers": 1,
            "num_attention_heads": 2,
            "num_key_value_heads": 2,
            "head_dim": 8,
            "intermediate_size": 32,
        },
        "alignment_head_config": {
            "word_timestamp_layer": 1,
            "vocab_size": 48,
            "word_boundary_layer": 1,
            "hidden_size": 16,
            "kernel_size": 3,
            "word_boundary_dilations": [1, 2, 4, 8],
        },
    }
    (model_dir / "config.json").write_text(json.dumps(hf_cfg), encoding="utf-8")

    required_controls = [
        "\u2581",
        "<|startofcontext|>",
        "<|startoftranscript|>",
        "<|endoftext|>",
        "<|nospeech|>",
        "<|pnc|>",
        "<|nopnc|>",
        "<|clean|>",
        "<|verbatim|>",
        "<|unklang|>",
        *(f"<|{lang}|>" for lang in sorted(COHERE_SUPPORTED_LANGUAGES)),
    ]
    vocab = {f"tok_{i}": i for i in range(64)}
    for idx, tok in enumerate(required_controls):
        vocab.pop(f"tok_{idx}")
        vocab[tok] = idx
    for i in range(48, 56):
        vocab.pop(f"tok_{i}")
        vocab[f"<|spltoken{i}|>"] = i
    (model_dir / "tokenizer.json").write_text(
        json.dumps({"model": {"vocab": vocab}, "added_tokens": []}), encoding="utf-8"
    )

    emb = rng.normal(0.0, 0.08, size=(64, 16)).astype(np.float32)
    unused_dir = np.ones((16,), dtype=np.float32) / 4.0
    for i in range(48, 56):
        emb[i] = unused_dir * 0.04
    for idx in range(len(required_controls)):
        v = rng.normal(0.0, 0.1, size=(16,)).astype(np.float32)
        v -= np.dot(v, unused_dir) * unused_dir
        emb[idx] = v / np.linalg.norm(v) * 0.35

    # Mix BF16 (embedding + L0 encoder), F16 (L1 encoder), F32, I64 (skipped), plus a large unreferenced
    # decoder tensor (~16 MiB in F32) that Step 2 MUST NEVER load into RAM.
    enc_bf16 = rng.normal(0.0, 0.05, size=(32, 16)).astype(np.float32)
    enc_f16 = rng.normal(0.0, 0.05, size=(16, 16)).astype(np.float16)
    huge_unused_dec = np.zeros((2048, 2048), dtype=np.float16)  # 8 MiB on disk, 16 MiB if materialized in FP32
    st_path = model_dir / "model.stock.safetensors"
    _write_mixed_dtype_safetensors(
        st_path,
        [
            ("transf_decoder._decoder.embedding.token_embedding.weight", "BF16", emb.shape, _f32_to_bf16_bytes(emb)),
            ("encoder.layers.0.feed_forward1.gate_proj.weight", "BF16", enc_bf16.shape, _f32_to_bf16_bytes(enc_bf16)),
            ("encoder.layers.1.self_attn.linear_out.weight", "F16", enc_f16.shape, enc_f16.tobytes()),
            ("encoder.layers.0.conv.batch_norm.num_batches_tracked", "I64", (1,), np.array([1], dtype="<i8").tobytes()),
            (
                "transf_decoder._decoder.layers.0.self_attn.q_proj.weight",
                "F16",
                huge_unused_dec.shape,
                huge_unused_dec.tobytes(),
            ),
        ],
        metadata={"residual_stream_scale": "64"},
    )

    # Dry-run must NEVER load the full exporter module or call load_raw_safetensors_f32.
    def _forbid_exporter() -> object:
        raise AssertionError("dry-run must stream checkpoint tensors without loading full exporter")

    monkeypatch.setattr(cohere_pipeline, "load_exporter_module", _forbid_exporter)

    tracemalloc.start()
    try:
        rep = run_cohere_pipeline(model_dir, dry_run=True, allow_missing_fp8_scales=True)
        _, peak_bytes = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()

    assert rep["passed"] is True
    assert rep["weight_audit"]["vitality"]["checked_count"] == 20
    # Peak Python heap must stay strictly below the 16 MiB unreferenced decoder tensor!
    assert peak_bytes < 4 * 1024 * 1024, f"Step 2 materialized too much memory: {peak_bytes / (1024 * 1024):.2f} MiB"

    # Non-finite BF16 tensor in streamed read must fail loudly.
    bad_emb = emb.copy()
    bad_emb[0, 0] = np.nan
    bad_path = tmp_path / "nan_bf16.safetensors"
    _write_mixed_dtype_safetensors(
        bad_path,
        [
            (
                "transf_decoder._decoder.embedding.token_embedding.weight",
                "BF16",
                bad_emb.shape,
                _f32_to_bf16_bytes(bad_emb),
            )
        ],
    )
    with cohere_pipeline.StreamingSafetensorsF32(bad_path) as stream:
        with pytest.raises(ValueError, match="Non-finite"):
            _ = stream["transf_decoder._decoder.embedding.token_embedding.weight"]


@pytest.mark.parametrize(
    'fault',
    ['control', 'eos', 'shape', 'cross_kv_gqa_shape', 'ordering', 'dead_mask', 'fp8_vector', 'fp8_empty'],
)
def test_promotion_checks_runtime_inputs_not_only_names(tmp_path: Path, fault: str) -> None:
    from safetensors import safe_open
    from safetensors.numpy import load_file

    root = _make_synthetic_cohere_bundle(tmp_path, precision='q8', buckets=(112,))
    if fault in ('control', 'eos'):
        path = root / 'cohere_vocab.json'
        vocab = json.loads(path.read_text())
        if fault == 'control':
            vocab['control_ids']['<|pnc|>'] = vocab['control_ids']['<|clean|>']
        else:
            vocab['nospeech_id'] = vocab['eos_id']
        path.write_text(json.dumps(vocab))
    elif fault in ('shape', 'cross_kv_gqa_shape', 'ordering'):
        path = root / 'cpu_head.safetensors'
        with safe_open(path, framework='numpy') as head:
            meta = head.metadata()
        tensors = load_file(path)
        if fault == 'shape':
            for key in ('dec.0.self.qkv.q', 'dec.0.self.qkv.scale'):
                tensors[key] = tensors[key][:1]
        elif fault == 'cross_kv_gqa_shape':
            # Regression test: cross-attention is full q_heads MHA (2*q=32), never GQA kv_heads (2*kv=16).
            for key in ('dec.0.cross.kv.q', 'dec.0.cross.kv.scale'):
                tensors[key] = tensors[key][:16].copy()
        else:
            for key in ('dec.embed_special.ids', 'dec.embed_special.vecs'):
                tensors[key] = tensors[key][::-1].copy()
        save_file(tensors, path, metadata=meta)
    elif fault == 'dead_mask':
        path = root / 'encoder_t112.mlmodelc' / 'model.mil'
        path.write_text(path.read_text().replace('identity(x = enc_final_masked)', 'identity(x = enc_final_norm_out)'))
    else:
        path = tmp_path / 'fp8_scales.safetensors'
        tensors = load_file(path)
        tensors['0.self_attn.qkv_proj'] = np.array([12., 2000.] if fault == 'fp8_vector' else [], dtype=np.float32)
        save_file(tensors, path)
    with pytest.raises(ValueError):
        verify_cohere_bundle(root, verify_sha256=False)


def test_pipeline_rejects_output_aliases_before_inspecting_weights(tmp_path: Path) -> None:
    model = tmp_path / 'model'
    model.mkdir()
    target = model / 'coreml_q4'
    for out, report in ((model, None), (tmp_path, None), (target, target / 'cpu_head.safetensors'),
                        (target, model / 'model.stock.safetensors')):
        with pytest.raises(ValueError, match='overlap'):
            run_cohere_pipeline(model, out, report_json=report)
    with pytest.raises(ValueError, match='112'):
        run_cohere_pipeline(model, buckets=(32,))


def test_jetsam_requires_positive_measured_bytes_and_known_precision() -> None:
    from ane_weights.cohere.spec import validate_bundle_jetsam_budget

    for prec, size, stages in [('other', 1, {112: [1]}), ('q4', 0, {112: [1]}), ('q8', 1, {}),
                               ('q4', 1, {112: [-1]}), ('q4', 1, {112: []})]:
        with pytest.raises(ValueError):
            validate_bundle_jetsam_budget(CohereConfig.cohere_2b(), precision=prec, cpu_head_bytes=size,
                                          stage_bytes_by_bucket=stages)


def test_verify_cohere_bundle_enforces_pw2_down_gauge_chain(tmp_path: Path) -> None:
    """verify_cohere_bundle enforces l{i}_dw -> l{i}_pw2_silu -> l{i}_pw2_gauge (* 0.25) -> l{i}_pw2."""
    b_ok = _make_synthetic_cohere_bundle(tmp_path / "pw2_ok", precision="q8", buckets=(16,))
    rep_ok = verify_cohere_bundle(b_ok, verify_sha256=True)
    assert rep_ok["stages"]["encoder_t16.mlmodelc"]["pw2_gauged_ops"] == 2

    b_no_pw2 = _make_synthetic_cohere_bundle(
        tmp_path / "pw2_missing", precision="q8", buckets=(16,), omit_pw2_gauge=True
    )
    with pytest.raises(ValueError, match="Conformer l0_pw2 missing input gauge"):
        verify_cohere_bundle(b_no_pw2, verify_sha256=False)
    rep_legacy = verify_cohere_bundle(b_no_pw2, allow_legacy_ungauged=True, verify_sha256=False)
    assert rep_legacy["passed"] is True
    assert rep_legacy["stages"]["encoder_t16.mlmodelc"]["pw2_gauged_ops"] == 0

    mil_path = b_ok / "encoder_t16.mlmodelc" / "model.mil"
    orig_mil = mil_path.read_text(encoding="utf-8")
    for tampered, expected_err in (
        (
            orig_mil.replace(
                'string("l0_pw2_gauge_y"), val = fp16(0.25)', 'string("l0_pw2_gauge_y"), val = fp16(0.5)', 1
            ),
            "l0_pw2_gauge input gauge=0.5, expected 0.25",
        ),
        (
            orig_mil.replace(
                "conv(weight = l0_pw2_w, x = l0_pw2_gauge)", "conv(weight = l0_pw2_w, x = l0_pw2_silu)", 1
            ),
            "l0_pw2 does not consume l0_pw2_gauge",
        ),
        (
            orig_mil.replace("silu(x = l0_dw)", "silu(x = x)", 1),
            "l0_pw2_silu does not consume l0_dw",
        ),
    ):
        assert tampered != orig_mil
        mil_path.write_text(tampered, encoding="utf-8")
        with pytest.raises(ValueError, match=expected_err):
            verify_cohere_bundle(b_ok, verify_sha256=False)
    # Partial gauge chain (l0_pw2_silu present without l0_pw2_gauge) fails even under allow_legacy_ungauged=True.
    partial_mil = orig_mil.replace('name = string("l0_pw2_gauge")', 'name = string("l0_pw2_dropped")', 1)
    assert partial_mil != orig_mil
    mil_path.write_text(partial_mil, encoding="utf-8")
    with pytest.raises(ValueError, match="partial gauge chain"):
        verify_cohere_bundle(b_ok, allow_legacy_ungauged=True, verify_sha256=False)
    mil_path.write_text(orig_mil, encoding="utf-8")


def test_verify_cohere_bundle_rejects_mixed_basis_partial_and_const_spoofed_gauges(tmp_path: Path) -> None:
    """Rejects mixed-layer/cross-bucket gauge basis, SwiGLU partial chains, and dead-const spoofing."""
    b_dual = _make_synthetic_cohere_bundle(tmp_path / "gauge_hardening", precision="q8", buckets=(16, 32))
    mil_16 = b_dual / "encoder_t16.mlmodelc" / "model.mil"
    orig_16 = mil_16.read_text(encoding="utf-8")

    # 1. Mixed-layer pw2 gauge basis (L0 gauged, L1 ungauged) MUST fail even with allow_legacy_ungauged=True.
    mixed_pw2 = orig_16.replace('name = string("l1_pw2_silu")', 'name = string("l1_pw2_silu_off")', 1).replace(
        'name = string("l1_pw2_gauge")', 'name = string("l1_pw2_gauge_off")', 1
    )
    assert mixed_pw2 != orig_16
    mil_16.write_text(mixed_pw2, encoding="utf-8")
    with pytest.raises(ValueError, match="mixed Conformer pw2 gauge basis"):
        verify_cohere_bundle(b_dual, allow_legacy_ungauged=True, verify_sha256=False)

    # 2. Mixed-layer SwiGLU gauge basis (L0 gauged, L1 ff1 ungauged) MUST fail even with allow_legacy_ungauged=True.
    mixed_swiglu = orig_16.replace(
        'name = string("l1_ff1_u_gauge")', 'name = string("l1_ff1_u_gauge_off")', 1
    ).replace('name = string("l1_ff1_mid")', 'name = string("l1_ff1_mid_off")', 1)
    mil_16.write_text(mixed_swiglu, encoding="utf-8")
    with pytest.raises(ValueError, match="mixed SwiGLU gauge basis"):
        verify_cohere_bundle(b_dual, allow_legacy_ungauged=True, verify_sha256=False)

    # 3. Partial SwiGLU chain (u_gauge present without mid) MUST fail even with allow_legacy_ungauged=True.
    partial_swiglu = orig_16.replace('name = string("l0_ff1_mid")', 'name = string("l0_ff1_mid_dropped")', 1)
    mil_16.write_text(partial_swiglu, encoding="utf-8")
    with pytest.raises(ValueError, match="SwiGLU l0_ff1_down has partial gauge chain"):
        verify_cohere_bundle(b_dual, allow_legacy_ungauged=True, verify_sha256=False)

    # 4. Dead-const spoofing on l0_ff1_u_gauge or l0_ff1_mid MUST fail closed.
    spoof_ug = orig_16.replace(
        "mul(x = x, y = l0_ff1_u_gauge_y)",
        "mul(x = l0_ff1_u_gauge_y, y = l0_ff1_u_gauge_y)",
        1,
    )
    mil_16.write_text(spoof_ug, encoding="utf-8")
    with pytest.raises(ValueError, match="l0_ff1_u_gauge missing dynamic activation input"):
        verify_cohere_bundle(b_dual, verify_sha256=False)

    spoof_mid = orig_16.replace(
        "mul(x = x, y = l0_ff1_u_gauge)",
        "mul(x = l0_ff1_u_gauge_y, y = l0_ff1_u_gauge)",
        1,
    )
    mil_16.write_text(spoof_mid, encoding="utf-8")
    with pytest.raises(ValueError, match="l0_ff1_mid missing dynamic gate input"):
        verify_cohere_bundle(b_dual, verify_sha256=False)

    # 5. Cross-bucket mixed gauge basis (T=16 completely ungauged pw2, T=32 gauged pw2) MUST fail under legacy flag.
    ungauged_16 = (
        orig_16.replace('name = string("l0_pw2_silu")', 'name = string("l0_pw2_silu_off")', 1)
        .replace('name = string("l0_pw2_gauge")', 'name = string("l0_pw2_gauge_off")', 1)
        .replace('name = string("l1_pw2_silu")', 'name = string("l1_pw2_silu_off")', 1)
        .replace('name = string("l1_pw2_gauge")', 'name = string("l1_pw2_gauge_off")', 1)
    )
    mil_16.write_text(ungauged_16, encoding="utf-8")
    with pytest.raises(ValueError, match="mixed gauge basis across bundle stages"):
        verify_cohere_bundle(b_dual, allow_legacy_ungauged=True, verify_sha256=False)
    mil_16.write_text(orig_16, encoding="utf-8")


def test_cohere_pipeline_gptq_w4_fail_fast_and_forwarding(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """run_cohere_pipeline validates --gptq-w4 invariants upfront and forwards GPTQ options to exporter."""
    from types import SimpleNamespace

    from ane_weights.cohere import pipeline as cohere_pipeline

    model_dir = tmp_path / "gptq_model"
    model_dir.mkdir()

    # Fail-fast BEFORE inspecting weights when precision != q4, missing calib inputs, or centered without bias corr.
    with pytest.raises(ValueError, match="--gptq-w4 requires precision='q4'"):
        run_cohere_pipeline(model_dir, precision="q8", gptq_w4=True, calib_dir=tmp_path)
    with pytest.raises(FileNotFoundError, match="Calibration corpus required for --gptq-w4"):
        run_cohere_pipeline(model_dir, precision="q4", gptq_w4=True)
    with pytest.raises(ValueError, match="--gptq-moment centered requires --gptq-bias-correction"):
        run_cohere_pipeline(
            model_dir,
            precision="q4",
            gptq_w4=True,
            calib_dir=tmp_path,
            gptq_moment="centered",
            gptq_bias_correction=False,
        )

    # End-to-end CLI forwarding check onto exporter.export_cohere_bundle.
    rng = np.random.default_rng(77)
    hf_cfg = {
        "model_type": "cohere_asr_v2",
        "encoder_config": {
            "hidden_size": 16,
            "num_hidden_layers": 2,
            "num_attention_heads": 2,
            "intermediate_size": 32,
            "conv_kernel_size": 5,
            "subsampling_factor": 8,
            "subsampling_conv_channels": 16,
            "num_mel_bins": 16,
            "rms_norm_eps": 2.44140625e-10,
            "rope_parameters": {"rope_theta": 10000.0},
        },
        "decoder_config": {
            "vocab_size": 64,
            "hidden_size": 16,
            "num_hidden_layers": 1,
            "num_attention_heads": 2,
            "num_key_value_heads": 2,
            "head_dim": 8,
            "intermediate_size": 32,
        },
        "alignment_head_config": {
            "word_timestamp_layer": 1,
            "vocab_size": 48,
            "word_boundary_layer": 1,
            "hidden_size": 16,
            "kernel_size": 3,
            "word_boundary_dilations": [1, 2, 4, 8],
        },
    }
    (model_dir / "config.json").write_text(json.dumps(hf_cfg), encoding="utf-8")
    required_controls = [
        "\u2581",
        "<|startofcontext|>",
        "<|startoftranscript|>",
        "<|endoftext|>",
        "<|nospeech|>",
        "<|pnc|>",
        "<|nopnc|>",
        "<|clean|>",
        "<|verbatim|>",
        "<|unklang|>",
        *(f"<|{lang}|>" for lang in sorted(COHERE_SUPPORTED_LANGUAGES)),
    ]
    vocab = {f"tok_{i}": i for i in range(64)}
    for idx, tok in enumerate(required_controls):
        vocab.pop(f"tok_{idx}")
        vocab[tok] = idx
    for i in range(48, 56):
        vocab.pop(f"tok_{i}")
        vocab[f"<|spltoken{i}|>"] = i
    (model_dir / "tokenizer.json").write_text(
        json.dumps({"model": {"vocab": vocab}, "added_tokens": []}), encoding="utf-8"
    )
    emb = rng.normal(0.0, 0.08, size=(64, 16)).astype(np.float32)
    unused_dir = np.ones((16,), dtype=np.float32) / 4.0
    for i in range(48, 56):
        emb[i] = unused_dir * 0.04
    for idx in range(len(required_controls)):
        v = rng.normal(0.0, 0.1, size=(16,)).astype(np.float32)
        v -= np.dot(v, unused_dir) * unused_dir
        emb[idx] = v / np.linalg.norm(v) * 0.35
    save_safetensors_numpy(
        model_dir / "model.stock.safetensors",
        {"transf_decoder._decoder.embedding.token_embedding.weight": emb},
        metadata={"residual_stream_scale": "64"},
    )

    captured_kwargs: dict[str, object] = {}

    def _fake_export(_m_dir: Path, st_bundle: Path, **kwargs: object) -> dict[str, object]:
        captured_kwargs.update(kwargs)
        built = _make_synthetic_cohere_bundle(st_bundle.parent, precision="q4", buckets=(112,), write_fp8_scales=False)
        assert built == st_bundle
        return {"precision": "q4", "gptq_w4": {"quantized_ops": 16}}

    monkeypatch.setattr(
        cohere_pipeline,
        "load_exporter_module",
        lambda: SimpleNamespace(export_cohere_bundle=_fake_export, GptqMomentMode=lambda m: f"mode:{m}"),
    )
    clip_wav = tmp_path / "calib.wav"
    clip_wav.write_bytes(b"stub")
    out_bundle = tmp_path / "promoted_q4"
    rc = cli_main(
        [
            "cohere-pipeline",
            "--model",
            str(model_dir),
            "--out",
            str(out_bundle),
            "--precision",
            "q4",
            "--buckets",
            "112",
            "--allow-missing-fp8-scales",
            "--skip-eval-gates",
            "--gptq-w4",
            "--calib-clips",
            str(clip_wav),
            "--gptq-damp-rel",
            "0.02",
            "--gptq-block-cols",
            "32",
            "--gptq-moment",
            "centered",
            "--gptq-bias-correction",
            "--no-gptq-actorder",
            "--gptq-skip-rtn-diag",
            "--no-gptq-multi-condition",
            "--no-gptq-oas-shrink",
            "--no-gptq-jlens",
            "--no-gptq-split-qkv",
            "--gptq-wk-obc",
            "--gptq-wk-use-col-weights",
            "--gptq-gptaq-alpha",
            "0.25",
        ]
    )
    assert rc == 0
    assert out_bundle.is_dir()
    assert captured_kwargs["gptq_w4"] is True
    assert captured_kwargs["calib_clips"] == (clip_wav,)
    assert captured_kwargs["gptq_damp_rel"] == pytest.approx(0.02)
    assert captured_kwargs["gptq_block_cols"] == 32
    assert captured_kwargs["gptq_moment_mode"] == "mode:centered"
    assert captured_kwargs["gptq_bias_correction"] is True
    assert captured_kwargs["gptq_actorder"] is False
    assert captured_kwargs["gptq_compute_rtn_baseline"] is False
    assert captured_kwargs["gptq_multi_condition"] is False
    assert captured_kwargs["gptq_oas_shrink"] is False
    assert captured_kwargs["gptq_jlens"] is False
    assert captured_kwargs["gptq_split_qkv_fisher"] is False
    assert captured_kwargs["gptq_wk_obc"] is True
    assert captured_kwargs["gptq_wk_use_col_weights"] is True
    assert captured_kwargs["gptq_gptaq_alpha"] == pytest.approx(0.25)
    assert not list(out_bundle.glob(".*.tmp"))


def _make_minimal_cohere_checkpoint_dir(root: Path, *, filename: str, metadata: dict[str, str] | None = None) -> Path:
    rng = np.random.default_rng(20261215)
    root.mkdir(parents=True, exist_ok=True)
    hf_cfg = {
        "model_type": "cohere_asr_v2",
        "encoder_config": {
            "hidden_size": 16,
            "num_hidden_layers": 2,
            "num_attention_heads": 2,
            "intermediate_size": 32,
            "conv_kernel_size": 5,
            "subsampling_factor": 8,
            "subsampling_conv_channels": 16,
            "num_mel_bins": 16,
            "rms_norm_eps": 2.44140625e-10,
            "rope_parameters": {"rope_theta": 10000.0},
        },
        "decoder_config": {
            "vocab_size": 64,
            "hidden_size": 16,
            "num_hidden_layers": 1,
            "num_attention_heads": 4,
            "num_key_value_heads": 2,
            "head_dim": 4,
            "intermediate_size": 32,
        },
        "alignment_head_config": {
            "word_timestamp_layer": 1,
            "vocab_size": 48,
            "word_boundary_layer": 1,
            "hidden_size": 16,
            "kernel_size": 3,
            "word_boundary_dilations": [1, 2, 4, 8],
        },
    }
    (root / "config.json").write_text(json.dumps(hf_cfg), encoding="utf-8")
    required_controls = [
        "\u2581",
        "<|startofcontext|>",
        "<|startoftranscript|>",
        "<|endoftext|>",
        "<|nospeech|>",
        "<|pnc|>",
        "<|nopnc|>",
        "<|clean|>",
        "<|verbatim|>",
        "<|unklang|>",
        *(f"<|{lang}|>" for lang in sorted(COHERE_SUPPORTED_LANGUAGES)),
    ]
    vocab = {f"tok_{i}": i for i in range(64)}
    for idx, tok in enumerate(required_controls):
        vocab.pop(f"tok_{idx}")
        vocab[tok] = idx
    for i in range(48, 56):
        vocab.pop(f"tok_{i}")
        vocab[f"<|spltoken{i}|>"] = i
    (root / "tokenizer.json").write_text(
        json.dumps({"model": {"vocab": vocab}, "added_tokens": []}), encoding="utf-8"
    )
    emb = rng.normal(0.0, 0.08, size=(64, 16)).astype(np.float32)
    unused_dir = np.ones((16,), dtype=np.float32) / 4.0
    for i in range(48, 56):
        emb[i] = unused_dir * 0.04
    for idx in range(len(required_controls)):
        v = rng.normal(0.0, 0.1, size=(16,)).astype(np.float32)
        v -= np.dot(v, unused_dir) * unused_dir
        emb[idx] = v / np.linalg.norm(v) * 0.35
    meta = {"residual_stream_scale": "64"}
    if metadata:
        meta.update(metadata)
    save_safetensors_numpy(
        root / filename,
        {"transf_decoder._decoder.embedding.token_embedding.weight": emb},
        metadata=meta,
    )
    return root


def test_baseline_fail_closed_derived_detection_and_pipeline_provenance(tmp_path: Path) -> None:
    stock_dir = _make_minimal_cohere_checkpoint_dir(tmp_path / "stock", filename="model.stock.safetensors")
    stock_audit = inspect_cohere_checkpoint(stock_dir)
    assert stock_audit.is_clean_stock is True
    assert stock_audit.source_sha256 is None
    assert stock_audit.derived_stage is None
    assert "source_sha256" not in stock_audit.to_dict()
    assert "derived_stage" not in stock_audit.to_dict()

    # Fail-closed: ANY value for ane_weights_derived marks checkpoint non-stock (not just "1").
    spoof_dir = _make_minimal_cohere_checkpoint_dir(
        tmp_path / "derived_zero",
        filename="model.stock.safetensors",
        metadata={DERIVED_META_KEY: "0"},
    )
    spoof_audit = inspect_cohere_checkpoint(spoof_dir)
    assert spoof_audit.is_clean_stock is False

    # Properly stamped derived checkpoint exposes source_sha256 and derived_stage through baseline & pipeline.
    src_sha = "a" * 64
    derived_stage = "cohere_weight_edit_nullspace"
    derived_dir = _make_minimal_cohere_checkpoint_dir(
        tmp_path / "derived_ok",
        filename="model.safetensors",
        metadata=derived_safetensors_metadata(derived_stage, src_sha),
    )
    d_audit = inspect_cohere_checkpoint(derived_dir)
    assert d_audit.is_clean_stock is False
    assert d_audit.source_sha256 == src_sha
    assert d_audit.derived_stage == derived_stage
    assert d_audit.to_dict()["source_sha256"] == src_sha
    assert d_audit.to_dict()["derived_stage"] == derived_stage

    with pytest.raises(ValueError, match="Refusing non-stock source checkpoint"):
        run_cohere_pipeline(derived_dir, dry_run=True, allow_missing_fp8_scales=True)

    rep = run_cohere_pipeline(derived_dir, dry_run=True, allow_derived_source=True, allow_missing_fp8_scales=True)
    assert rep["stock_audit"]["is_clean_stock"] is False
    assert rep["stock_audit"]["source_sha256"] == src_sha
    assert rep["stock_audit"]["derived_stage"] == derived_stage

    # verify_cohere_bundle surfaces derived provenance from cpu_head.safetensors without rejecting derived bundles.
    from safetensors import safe_open
    from safetensors.numpy import load_file

    bundle = _make_synthetic_cohere_bundle(tmp_path / "verify_prov", precision="q8", buckets=(16,))
    stock_ver = verify_cohere_bundle(bundle, verify_sha256=False)
    assert DERIVED_META_KEY not in stock_ver["cpu_head"]
    assert SOURCE_SHA_META_KEY not in stock_ver["cpu_head"]

    head_path = bundle / "cpu_head.safetensors"
    with safe_open(head_path, framework="numpy") as fh:
        head_meta = dict(fh.metadata())
    head_meta.update(derived_safetensors_metadata(derived_stage, src_sha))
    save_file(load_file(head_path), str(head_path), metadata=head_meta)
    record_file_in_bundle_manifest(bundle, head_path)

    derived_ver = verify_cohere_bundle(bundle, verify_sha256=True)
    assert derived_ver["passed"] is True
    assert derived_ver["cpu_head"][DERIVED_META_KEY] == "1"
    assert derived_ver["cpu_head"][SOURCE_SHA_META_KEY] == src_sha
    assert derived_ver["cpu_head"][STAGE_META_KEY] == derived_stage


def test_export_cpu_head_and_vocab_propagates_derived_provenance_only(tmp_path: Path) -> None:
    from collections.abc import Iterator, Mapping

    exporter = load_exporter_module()
    model_dir = _make_minimal_cohere_checkpoint_dir(tmp_path / "src_model", filename="model.stock.safetensors")
    cfg = inspect_cohere_checkpoint(model_dir).config
    rng = np.random.default_rng(42)

    from safetensors.numpy import load_file

    emb = load_file(model_dir / "model.stock.safetensors")[
        "transf_decoder._decoder.embedding.token_embedding.weight"
    ]
    h = cfg.dec_hidden
    q = cfg.dec_q_heads * cfg.dec_head_dim
    kv = cfg.dec_kv_heads * cfg.dec_head_dim
    weights: dict[str, np.ndarray] = {
        "preprocessor.featurizer.fb": np.ones((cfg.mel_bins, 17), dtype=np.float32),
        "preprocessor.featurizer.window": np.ones((32,), dtype=np.float32),
        "encoder.pre_encode.conv.0.weight": np.ones((16, 1, 3, 3), dtype=np.float32),
        "encoder.pre_encode.conv.0.bias": np.zeros((16,), dtype=np.float32),
        "encoder.pre_encode.conv.2.weight": np.ones((16, 1, 3, 3), dtype=np.float32),
        "encoder.pre_encode.conv.2.bias": np.zeros((16,), dtype=np.float32),
        "encoder.pre_encode.conv.3.weight": np.ones((256, 256, 1, 1), dtype=np.float32),
        "encoder.pre_encode.conv.3.bias": np.zeros((256,), dtype=np.float32),
        "encoder.pre_encode.conv.5.weight": np.ones((16, 1, 3, 3), dtype=np.float32),
        "encoder.pre_encode.conv.5.bias": np.zeros((16,), dtype=np.float32),
        "encoder.pre_encode.conv.6.weight": np.ones((256, 256, 1, 1), dtype=np.float32),
        "encoder.pre_encode.conv.6.bias": np.zeros((256,), dtype=np.float32),
        "encoder.pre_encode.out.weight": np.ones((cfg.enc_hidden, 16), dtype=np.float32),
        "encoder.pre_encode.out.bias": np.zeros((cfg.enc_hidden,), dtype=np.float32),
        "transf_decoder._decoder.embedding.token_embedding.weight": emb,
        "transf_decoder._decoder.encoder_bridge.weight": np.eye(h, cfg.enc_hidden, dtype=np.float32),
        "transf_decoder._decoder.final_norm.weight": np.ones((h,), dtype=np.float32),
        "transf_decoder._decoder.layers.0.self_norm.weight": np.ones((h,), dtype=np.float32),
        "transf_decoder._decoder.layers.0.self_attention.q_proj.weight": rng.normal(0, 0.1, (q, h)).astype(np.float32),
        "transf_decoder._decoder.layers.0.self_attention.k_proj.weight": rng.normal(0, 0.1, (kv, h)).astype(np.float32),
        "transf_decoder._decoder.layers.0.self_attention.v_proj.weight": rng.normal(0, 0.1, (kv, h)).astype(np.float32),
        "transf_decoder._decoder.layers.0.self_attention.o_proj.weight": rng.normal(0, 0.1, (h, q)).astype(np.float32),
        "transf_decoder._decoder.layers.0.self_attention.q_norm.weight": np.ones((cfg.dec_head_dim,), dtype=np.float32),
        "transf_decoder._decoder.layers.0.self_attention.k_norm.weight": np.ones((cfg.dec_head_dim,), dtype=np.float32),
        "transf_decoder._decoder.layers.0.cross_norm.weight": np.ones((h,), dtype=np.float32),
        "transf_decoder._decoder.layers.0.cross_attention.q_proj.weight": rng.normal(0, 0.1, (q, h)).astype(np.float32),
        "transf_decoder._decoder.layers.0.cross_attention.k_proj.weight": rng.normal(0, 0.1, (q, h)).astype(np.float32),
        "transf_decoder._decoder.layers.0.cross_attention.v_proj.weight": rng.normal(0, 0.1, (q, h)).astype(np.float32),
        "transf_decoder._decoder.layers.0.cross_attention.o_proj.weight": rng.normal(0, 0.1, (h, q)).astype(np.float32),
        "transf_decoder._decoder.layers.0.cross_attention.q_norm.weight": np.ones(
            (cfg.dec_head_dim,), dtype=np.float32
        ),
        "transf_decoder._decoder.layers.0.cross_attention.k_norm.weight": np.ones(
            (cfg.dec_head_dim,), dtype=np.float32
        ),
        "transf_decoder._decoder.layers.0.ffn_norm.weight": np.ones((h,), dtype=np.float32),
        "transf_decoder._decoder.layers.0.ffn.gate_proj.weight": rng.normal(
            0, 0.1, (cfg.dec_ffn, h)
        ).astype(np.float32),
        "transf_decoder._decoder.layers.0.ffn.up_proj.weight": rng.normal(
            0, 0.1, (cfg.dec_ffn, h)
        ).astype(np.float32),
        "transf_decoder._decoder.layers.0.ffn.down_proj.weight": rng.normal(
            0, 0.1, (h, cfg.dec_ffn)
        ).astype(np.float32),
    }

    # 1. Clean stock export keeps exact base metadata keys unchanged.
    stock_out = tmp_path / "out_stock"
    stock_out.mkdir()
    exporter.export_cpu_head_and_vocab(model_dir, weights, cfg, stock_out, source_meta={"residual_stream_scale": "64"})
    stock_head_meta = read_safetensors_metadata(stock_out / "cpu_head.safetensors")
    assert set(stock_head_meta) == {
        "model_family",
        "schema_version",
        "quant_format",
        "ane_residual_scale",
        "decoder_swiglu_gauge",
    }
    assert stock_head_meta["decoder_swiglu_gauge"] == "8.0"

    # 2. Explicit derived source_meta propagates provenance keys into cpu_head.safetensors.
    derived_meta = derived_safetensors_metadata("cohere_weight_edit_combined", "b" * 64)
    derived_out = tmp_path / "out_derived"
    derived_out.mkdir()
    exporter.export_cpu_head_and_vocab(model_dir, weights, cfg, derived_out, source_meta=derived_meta)
    derived_head_meta = read_safetensors_metadata(derived_out / "cpu_head.safetensors")
    assert derived_head_meta[DERIVED_META_KEY] == "1"
    assert derived_head_meta[SOURCE_SHA_META_KEY] == "b" * 64
    assert derived_head_meta[STAGE_META_KEY] == "cohere_weight_edit_combined"
    assert derived_head_meta["schema_version"] == "cohere_cpu_head_v2"

    # 3. Fallback to weights.metadata when source_meta is omitted.
    class _MetaWeights(Mapping[str, np.ndarray]):
        def __init__(self, data: dict[str, np.ndarray], metadata: dict[str, str]) -> None:
            self._data = data
            self.metadata = metadata

        def __getitem__(self, k: str) -> np.ndarray:
            return self._data[k]

        def __iter__(self) -> Iterator[str]:
            return iter(self._data)

        def __len__(self) -> int:
            return len(self._data)

    attr_out = tmp_path / "out_derived_attr"
    attr_out.mkdir()
    exporter.export_cpu_head_and_vocab(model_dir, _MetaWeights(weights, derived_meta), cfg, attr_out)
    attr_meta = read_safetensors_metadata(attr_out / "cpu_head.safetensors")
    assert attr_meta[DERIVED_META_KEY] == "1"
    assert attr_meta[SOURCE_SHA_META_KEY] == "b" * 64
    assert attr_meta[STAGE_META_KEY] == "cohere_weight_edit_combined"


def test_cohere_pipeline_fail_closed_promotion_standalone_quality_and_vocab_gates(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import subprocess
    from types import SimpleNamespace

    from ane_weights import asr_metrics as am
    from ane_weights.cohere import pipeline as cohere_pipeline

    # 1. Omitting both --eval-stream and --skip-eval-gates fails closed without promoting.
    model_dir = _make_minimal_cohere_checkpoint_dir(tmp_path / "fc_model", filename="model.stock.safetensors")
    out_bundle = tmp_path / "should_not_promote"
    with pytest.raises(ValueError, match="--skip-eval-gates"):
        run_cohere_pipeline(model_dir, out_bundle, precision="q4", buckets=(112,), allow_missing_fp8_scales=True)
    assert not out_bundle.exists()

    # Explicitly opting in with skip_eval_gates=True promotes cleanly.
    def _fake_export(_m_dir: Path, st_bundle: Path, **_kwargs: object) -> dict[str, object]:
        _make_synthetic_cohere_bundle(st_bundle.parent, precision="q4", buckets=(112,), write_fp8_scales=False)
        return {"precision": "q4"}

    monkeypatch.setattr(
        cohere_pipeline,
        "load_exporter_module",
        lambda: SimpleNamespace(export_cohere_bundle=_fake_export, GptqMomentMode=lambda m: f"mode:{m}"),
    )
    rep_skip = run_cohere_pipeline(
        model_dir,
        out_bundle,
        precision="q4",
        buckets=(112,),
        allow_missing_fp8_scales=True,
        skip_eval_gates=True,
    )
    assert rep_skip["passed"] is True and rep_skip["promoted"] is True
    assert rep_skip["release_allowed"] is False
    assert rep_skip["local_unverified"] is True
    assert rep_skip["fsm"]["state"] == "local_unverified"
    assert rep_skip["gates"] == {
        "skipped": True,
        "skip_eval_gates": True,
        "release_eligible": False,
        "status": "local_unverified",
    }
    assert Path(rep_skip["evidence_dir"]).is_dir()
    assert (Path(rep_skip["evidence_dir"]) / "pipeline_report.json").is_file()
    assert out_bundle.is_dir()

    # 2. Standalone quality gate (eval_stream without baseline_quality_json) fails closed on bad exports.
    def _run_standalone(
        summary_payload: dict[str, object], *, eval_mode: str = "batch"
    ) -> tuple[bool, dict[str, object]]:
        def _fake_sub(cmd: list[str], **_kwargs: object) -> subprocess.CompletedProcess[str]:
            out_path = Path(cmd[cmd.index("--json") + 1])
            out_path.parent.mkdir(parents=True, exist_ok=True)
            cfg = cmd[cmd.index("--configs") + 1]
            out_path.write_text(json.dumps({cfg: summary_payload}), encoding="utf-8")
            return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

        monkeypatch.setattr(subprocess, "run", _fake_sub)
        return run_quality_and_bench_gates(
            staging_model_root=tmp_path,
            precision="q4",
            eval_stream_bin=tmp_path / "eval-stream",
            bench_bin=None,
            baseline_quality_json=None,
            baseline_bench_json=None,
            lang="en",
            snr_sweep=False,
            eval_mode=eval_mode,
            artifacts_dir=tmp_path / f"standalone_{eval_mode}",
        )

    def _row(cat: str, ref: str, hyp: str) -> dict[str, object]:
        return am.score_row(
            {"id": f"{cat}_{len(ref)}", "category": cat, "wav": "/t/a.wav", "ref": ref},
            {
                "wav": "/t/a.wav",
                "text": hyp,
                "eval_count": 1,
                "encoder_ms": 4.0,
                "total_ms": 6.0,
                "audio_s": 1.0,
                "duty_pct": 0.4,
            },
        )

    good_summary = am.summarize([_row("clean", "hello world today", "hello world today"), _row("nonspeech", "", "")])
    good_summary["severe_noise_norm_wer_pct"] = 12.5
    ok_pass, ok_rep = _run_standalone(good_summary, eval_mode="live")
    assert ok_pass is True and ok_rep["quality"]["passed"] is True
    assert ok_rep["quality"]["standalone_gate"]["passed"] is True

    # 2a. Non-speech hallucination fails standalone gate.
    halluc_summary = am.summarize(
        [_row("clean", "hello world today", "hello world today"), _row("nonspeech", "", "thank you")]
    )
    h_pass, h_rep = _run_standalone(halluc_summary, eval_mode="batch")
    assert h_pass is False and h_rep["quality"]["passed"] is False
    assert any("nonspeech_hallucinated_words" in r for r in h_rep["quality"]["standalone_gate"]["failure_reasons"])

    # 2b. Single live adjacent duplicate warns within tolerance; repeated stutters fail standalone gate.
    stutter_minor = am.summarize(
        [
            _row("clean", "hello world today and every day", "hello hello world today and every day"),
            _row("clean2", "alpha beta gamma delta epsilon", "alpha beta gamma delta epsilon"),
        ]
    )
    sm_pass, sm_rep = _run_standalone(stutter_minor, eval_mode="live")
    assert sm_pass is True and any("adjacent_duplicates" in w for w in sm_rep["quality"]["standalone_gate"]["warnings"])
    stutter_summary = am.summarize(
        [
            _row("clean", "hello world today", "hello hello world today"),
            _row("clean2", "alpha beta gamma", "alpha alpha beta beta gamma gamma"),
        ]
    )
    s_pass, s_rep = _run_standalone(stutter_summary, eval_mode="live")
    assert s_pass is False and s_rep["quality"]["passed"] is False
    assert any("adjacent_duplicates" in r for r in s_rep["quality"]["standalone_gate"]["failure_reasons"])

    # 2c. 100% WER export fails standalone gate.
    bad_wer_summary = am.summarize([_row("clean", "hello world today", "completely wrong garbage")])
    w_pass, w_rep = _run_standalone(bad_wer_summary, eval_mode="batch")
    assert w_pass is False and w_rep["quality"]["passed"] is False
    assert any("normalized_speech_wer_pct" in r for r in w_rep["quality"]["standalone_gate"]["failure_reasons"])

    # 2d. NaN WER or NaN severe_noise_norm_wer_pct fails standalone gate.
    nan_summary = {**good_summary, "severe_noise_norm_wer_pct": float("nan")}
    n_pass, n_rep = _run_standalone(nan_summary, eval_mode="batch")
    assert n_pass is False and any(
        "severe_noise_norm_wer_pct" in r for r in n_rep["quality"]["standalone_gate"]["failure_reasons"]
    )

    # 3. CLI `cohere-pipeline verify` defaults to verify_sha256=True and supports --no-verify-sha256 opt-out.
    b_cli = _make_synthetic_cohere_bundle(tmp_path / "cli_sha_default", precision="q4", buckets=(16,))
    (b_cli / "encoder_t16.mlmodelc" / "metadata.json").write_text("  ", encoding="utf-8")
    with pytest.raises(ValueError, match="sha256 mismatch"):
        cli_main(["cohere-pipeline", "verify", "--bundle", str(b_cli)])
    assert cli_main(["cohere-pipeline", "verify", "--bundle", str(b_cli), "--no-verify-sha256"]) == 0

    # 4. Tightened cohere_vocab.json validation: special_ids invariants and <0xHH> byte-piece round-trip.
    b_voc = _make_synthetic_cohere_bundle(tmp_path / "vocab_checks", precision="q4", buckets=(16,))
    voc_path = b_voc / "cohere_vocab.json"
    orig_voc = json.loads(voc_path.read_text(encoding="utf-8"))

    # Valid <0xHH> byte fallback pieces pass.
    ok_bytes_voc = json.loads(json.dumps(orig_voc))
    ok_bytes_voc["pieces"][40] = "<0x41>"
    ok_bytes_voc["pieces"][41] = "<0xC3>"
    ok_bytes_voc["pieces"][42] = "<0xA9>"
    voc_path.write_text(json.dumps(ok_bytes_voc), encoding="utf-8")
    assert verify_cohere_bundle(b_voc, verify_sha256=False)["passed"] is True

    # Unsorted / duplicate / out-of-range / incomplete special_ids rejected.
    bad_special_cases = [
        ("unsorted", list(reversed(orig_voc["special_ids"])), "strictly sorted"),
        ("duplicate", orig_voc["special_ids"] + [orig_voc["special_ids"][-1]], "strictly sorted"),
        ("out_of_range", orig_voc["special_ids"] + [999], "out of range"),
        (
            "missing_control",
            [sid for sid in orig_voc["special_ids"] if sid != orig_voc["eos_id"]],
            "missing required control",
        ),
    ]
    for _label, bad_sids, err_pat in bad_special_cases:
        v_bad = json.loads(json.dumps(orig_voc))
        v_bad["special_ids"] = bad_sids
        voc_path.write_text(json.dumps(v_bad), encoding="utf-8")
        with pytest.raises(ValueError, match=err_pat):
            verify_cohere_bundle(b_voc, verify_sha256=False)

    # Malformed <0xGG>, duplicate byte piece, and byte piece inside special_ids all rejected.
    v_mal = json.loads(json.dumps(orig_voc))
    v_mal["pieces"][40] = "<0xGG>"
    voc_path.write_text(json.dumps(v_mal), encoding="utf-8")
    with pytest.raises(ValueError, match="malformed <0xHH>"):
        verify_cohere_bundle(b_voc, verify_sha256=False)

    v_dup = json.loads(json.dumps(orig_voc))
    v_dup["pieces"][40] = "<0x41>"
    v_dup["pieces"][41] = "<0x41>"
    voc_path.write_text(json.dumps(v_dup), encoding="utf-8")
    with pytest.raises(ValueError, match="duplicate <0xHH>"):
        verify_cohere_bundle(b_voc, verify_sha256=False)

    v_sp_byte = json.loads(json.dumps(orig_voc))
    v_sp_byte["pieces"][40] = "<0x41>"
    v_sp_byte["special_ids"] = sorted([*v_sp_byte["special_ids"], 40])
    voc_path.write_text(json.dumps(v_sp_byte), encoding="utf-8")
    with pytest.raises(ValueError, match="must not be in special_ids"):
        verify_cohere_bundle(b_voc, verify_sha256=False)


def test_verify_cohere_bundle_v3_matrix4_and_multifunction(tmp_path: Path) -> None:
    """Verifies cohere_cpu_head_v3 (Q4_b64) + MultiFunction MIL/manifest audit and fail-closed guards."""
    from ane_weights.cohere.hf_bundle import verify_cohere_bundle_manifest, write_cohere_bundle_manifest
    from ane_weights.cohere.spec import PW2_DOWN_GAUGE, SWIGLU_DOWN_GAUGE
    from ane_weights.mil_audit import audit_coreml_bundle_mil

    # 1. Start from a valid v2 dual-bucket bundle with dec_hidden=64 / enc_hidden=64 (divisible by 64 for Q4_b64).
    root = tmp_path / "mf_v3"
    bundle = root / "coreml_q4"
    bundle.mkdir(parents=True)
    cfg = CohereConfig(
        enc_hidden=64,
        enc_layers=2,
        enc_heads=4,
        enc_ffn=128,
        conv_kernel=5,
        subsampling_factor=8,
        subsampling_channels=16,
        mel_bins=16,
        dec_vocab=64,
        dec_hidden=64,
        dec_layers=1,
        dec_q_heads=4,
        dec_kv_heads=2,
        dec_head_dim=16,
        dec_ffn=128,
        ctc_layer=1,
        ctc_vocab=32,
        wb_layer=1,
        wb_hidden=16,
        wb_kernel=3,
        wb_dilations=(1,),
    )
    control_tokens = [
        "\u2581",
        "<|startofcontext|>",
        "<|startoftranscript|>",
        "<|endoftext|>",
        "<|nospeech|>",
        "<|pnc|>",
        "<|nopnc|>",
        "<|clean|>",
        "<|verbatim|>",
        "<|unklang|>",
        *[f"<|{lang}|>" for lang in sorted(COHERE_SUPPORTED_LANGUAGES)],
    ]
    pieces = [f"tok{i}" for i in range(cfg.dec_vocab)]
    control_ids: dict[str, int] = {}
    for idx, tok in enumerate(control_tokens):
        pieces[idx] = tok
        control_ids[tok] = idx
    pieces[cfg.dec_vocab - 2] = "<|spltoken0|>"
    pieces[cfg.dec_vocab - 1] = "<|spltoken1|>"
    special_ids = sorted(i for i, p in enumerate(pieces) if p.startswith("<|"))
    (bundle / "cohere_vocab.json").write_text(
        json.dumps(
            {
                "model_type": "cohere_asr_v2",
                "enc_layers": cfg.enc_layers,
                "enc_hidden": cfg.enc_hidden,
                "enc_heads": cfg.enc_heads,
                "enc_ffn": cfg.enc_ffn,
                "dec_vocab": cfg.dec_vocab,
                "dec_hidden": cfg.dec_hidden,
                "dec_layers": cfg.dec_layers,
                "dec_q_heads": cfg.dec_q_heads,
                "dec_kv_heads": cfg.dec_kv_heads,
                "dec_head_dim": cfg.dec_head_dim,
                "dec_ffn": cfg.dec_ffn,
                "eos_id": control_ids["<|endoftext|>"],
                "nospeech_id": control_ids["<|nospeech|>"],
                "control_ids": control_ids,
                "special_ids": special_ids,
                "pieces": pieces,
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    rng = np.random.default_rng(7)
    emb = rng.normal(0.0, 1.0, (cfg.dec_vocab, cfg.dec_hidden)).astype(np.float32)
    emb[cfg.dec_vocab - 2] = np.linspace(1.0, 2.0, cfg.dec_hidden, dtype=np.float32)
    emb[cfg.dec_vocab - 1] = np.linspace(1.0, 2.0, cfg.dec_hidden, dtype=np.float32)

    def quant_q4(mat: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        r, c = mat.shape
        g = mat.reshape(r, c // 64, 64)
        sc = (np.max(np.abs(g), axis=2) / 7.0).astype(np.float16)
        sf = sc.astype(np.float32)
        q = np.where(sf[:, :, None] > 0, np.clip(np.rint(g / np.maximum(sf[:, :, None], 1e-12)), -7, 7), 0)
        u4 = (q.astype(np.int16) + 8).astype(np.uint8)
        return np.ascontiguousarray((u4[:, :, :32] | (u4[:, :, 32:] << 4)).reshape(r, c // 2)), np.ascontiguousarray(sc)

    lm_q, lm_sc = _quantize_matrix8(emb)
    override_ids = sorted({control_ids[tok] for tok in COHERE_SPECIAL_EMBED_OVERRIDE_TOKENS})
    cpu_tensors: dict[str, np.ndarray] = {
        "mel.filters": np.ones((16, 17), dtype=np.float32),
        "mel.window": np.ones((32,), dtype=np.float32),
        "sub.conv0.w": np.ones((16, 1, 3, 3), dtype=np.float32),
        "sub.conv0.b": np.zeros((16,), dtype=np.float32),
        "sub.dw1.w": np.ones((16, 1, 3, 3), dtype=np.float32),
        "sub.dw1.b": np.zeros((16,), dtype=np.float32),
        "sub.pw1.w": np.ones((16, 16), dtype=np.float16),
        "sub.pw1.b": np.zeros((16,), dtype=np.float32),
        "sub.dw2.w": np.ones((16, 1, 3, 3), dtype=np.float32),
        "sub.dw2.b": np.zeros((16,), dtype=np.float32),
        "sub.pw2.w": np.ones((16, 16), dtype=np.float16),
        "sub.pw2.b": np.zeros((16,), dtype=np.float32),
        "sub.out.w": np.ones((64, 64), dtype=np.float16),
        "sub.out.b": np.zeros((64,), dtype=np.float32),
        "dec.final_norm": np.ones((64,), dtype=np.float32),
        "dec.lm_head.q": lm_q,
        "dec.lm_head.scale": lm_sc,
        "dec.embed_special.ids": np.ascontiguousarray(np.array(override_ids, dtype=np.uint16)),
        "dec.embed_special.vecs": np.ascontiguousarray(emb[override_ids].astype(np.float32)),
        "dec.0.self_norm": np.ones((64,), dtype=np.float32),
        "dec.0.self.qn": np.ones((16,), dtype=np.float32),
        "dec.0.self.kn": np.ones((16,), dtype=np.float32),
        "dec.0.cross_norm": np.ones((64,), dtype=np.float32),
        "dec.0.cross.qn": np.ones((16,), dtype=np.float32),
        "dec.0.cross.kn": np.ones((16,), dtype=np.float32),
        "dec.0.ffn_norm": np.ones((64,), dtype=np.float32),
    }
    for name, shape in (
        ("dec.0.self.qkv", (128, 64)),
        ("dec.0.self.o", (64, 64)),
        ("dec.0.cross.q", (64, 64)),
        ("dec.0.cross.kv", (128, 64)),
        ("dec.0.cross.o", (64, 64)),
        ("dec.0.ffn.gu", (256, 64)),
        ("dec.0.ffn.down", (64, 128)),
    ):
        q4, s4 = quant_q4(rng.normal(0.0, 0.1, shape).astype(np.float32))
        cpu_tensors[name + ".q4"] = q4
        cpu_tensors[name + ".s4"] = s4

    res_scale = cohere_ane_residual_scale(cfg)
    v3_meta = {
        "model_family": "cohere_asr_v2",
        "schema_version": "cohere_cpu_head_v3",
        "quant_format": "matrix4_b64_layers_matrix8_lm_head",
        "ane_residual_scale": str(res_scale),
    }
    save_file(cpu_tensors, str(bundle / "cpu_head.safetensors"), metadata=v3_meta)

    fp8_tensors = {
        f"{l_idx}.{base}": np.array([12.0], dtype=np.float32)
        for l_idx in range(cfg.enc_layers)
        for base in (
            "feed_forward1.gate_proj",
            "feed_forward1.up_proj",
            "feed_forward1.down_proj",
            "self_attn.qkv_proj",
            "self_attn.o_proj",
            "conv.pointwise_conv1",
            "conv.pointwise_conv2",
            "feed_forward2.gate_proj",
            "feed_forward2.up_proj",
            "feed_forward2.down_proj",
        )
    }
    save_file(fp8_tensors, str(root / "fp8_scales.safetensors"))

    # 2. Build one shared-weight MultiFunction `encoder.mlmodelc` exposing `func t32` and `func t112`.
    enc_dir = bundle / "encoder.mlmodelc"
    (enc_dir / "weights").mkdir(parents=True)
    (enc_dir / "coremldata.bin").write_bytes(b"coreml")
    (enc_dir / "metadata.json").write_text("{}", encoding="utf-8")
    _, lifted_eps = ane_rmsnorm_exponent_gauge(cfg.rms_norm_eps, res_scale)
    eps_hex = float(np.float16(max(lifted_eps, 9.536743e-7))).hex()
    blob_bytes, offs = _build_milblob_v2(
        [
            (1, np.ones((1, 64, 1, 1), dtype=np.float16).tobytes(), 0),
            (11, np.zeros((64 * 64 // 2,), dtype=np.uint8).tobytes(), 0),
            (1, np.ones((1, 2, 1, 1, 16, 1), dtype=np.float16).tobytes(), 0),
            (1, np.ones((64, 1, 1, 5), dtype=np.float16).tobytes(), 0),
        ]
    )
    (enc_dir / "weights" / "weight.bin").write_bytes(blob_bytes)
    bf = "@model_path/weights/weight.bin"
    inv_swiglu_hex = float(np.float16(1.0 / SWIGLU_DOWN_GAUGE)).hex()
    inv_pw2_hex = float(np.float16(1.0 / PW2_DOWN_GAUGE)).hex()
    mil_lines = ["program(1.3)", "{"]
    for cap in (32, 112):
        mil_lines.append(
            f"    func t{cap}<ios18>(tensor<fp16, [1, 1, 1, {cap}]> attn_mask, "
            f"tensor<fp16, [1, 1, 1, {cap}]> valid_mask, tensor<fp16, [1, 64, 1, {cap}]> x) {{"
        )

        def emit_norm(prefix: str, in_var: str, t_cap: int = cap) -> None:
            mil_lines.extend(
                [
                    (
                        f"        tensor<fp16, [1, 64, 1, {t_cap}]> {prefix}_x2 = "
                        f'mul(x={in_var}, y={in_var})[name=string("{prefix}_x2")];'
                    ),
                    f'        fp16 {prefix}_eps_c = const()[name=string("{prefix}_eps_c"), val=fp16({eps_hex})];',
                    (
                        f"        tensor<fp16, [1, 1, 1, {t_cap}]> {prefix}_eps = "
                        f'add(x={prefix}_x2, y={prefix}_eps_c)[name=string("{prefix}_eps")];'
                    ),
                    (
                        f"        tensor<fp16, [1, 64, 1, 1]> {prefix}_g = "
                        f'const()[name=string("{prefix}_g"), val=tensor<fp16, [1, 64, 1, 1]>'
                        f'(BLOBFILE(path=string("{bf}"), offset=uint64({offs[0]})))];'
                    ),
                    (
                        f"        tensor<fp16, [1, 64, 1, {t_cap}]> {prefix}_out = "
                        f'mul(x={in_var}, y={prefix}_g)[name=string("{prefix}_out")];'
                    ),
                ]
            )

        cur = "x"
        for l_idx in range(cfg.enc_layers):
            for site in ("n1", "na", "nc", "n2"):
                emit_norm(f"l{l_idx}_{site}", cur)
            for suffix in COHERE_ENCODER_MIL_LINEAR_SUFFIXES:
                op = f"l{l_idx}_{suffix}"
                in_x = cur
                if suffix in ("ff1_down", "ff2_down"):
                    ff_tag = suffix.split("_", 1)[0]
                    mil_lines.extend(
                        [
                            (
                                f"        fp16 l{l_idx}_{ff_tag}_ug_c = "
                                f'const()[name=string("l{l_idx}_{ff_tag}_ug_c"), val=fp16({inv_swiglu_hex})];'
                            ),
                            (
                                f"        tensor<fp16, [1, 64, 1, {cap}]> l{l_idx}_{ff_tag}_u_gauge = "
                                f"mul(x={cur}, y=l{l_idx}_{ff_tag}_ug_c)"
                                f'[name=string("l{l_idx}_{ff_tag}_u_gauge")];'
                            ),
                            (
                                f"        tensor<fp16, [1, 64, 1, {cap}]> l{l_idx}_{ff_tag}_mid = "
                                f"mul(x=l{l_idx}_{ff_tag}_u_gauge, y={cur})"
                                f'[name=string("l{l_idx}_{ff_tag}_mid")];'
                            ),
                        ]
                    )
                    in_x = f"l{l_idx}_{ff_tag}_mid"
                elif suffix == "pw2":
                    mil_lines.extend(
                        [
                            (
                                f"        tensor<fp16, [64, 1, 1, 5]> l{l_idx}_dw_w = "
                                f'const()[name=string("l{l_idx}_dw_w"), val=tensor<fp16, [64, 1, 1, 5]>'
                                f'(BLOBFILE(path=string("{bf}"), offset=uint64({offs[3]})))];'
                            ),
                            (
                                f"        tensor<fp16, [1, 64, 1, {cap}]> l{l_idx}_dw = "
                                f'conv(weight=l{l_idx}_dw_w, x={cur})[name=string("l{l_idx}_dw")];'
                            ),
                            (
                                f"        tensor<fp16, [1, 64, 1, {cap}]> l{l_idx}_pw2_silu = "
                                f'silu(x=l{l_idx}_dw)[name=string("l{l_idx}_pw2_silu")];'
                            ),
                            (
                                f"        fp16 l{l_idx}_pw2_gc = "
                                f'const()[name=string("l{l_idx}_pw2_gc"), val=fp16({inv_pw2_hex})];'
                            ),
                            (
                                f"        tensor<fp16, [1, 64, 1, {cap}]> l{l_idx}_pw2_gauge = "
                                f"mul(x=l{l_idx}_pw2_silu, y=l{l_idx}_pw2_gc)"
                                f'[name=string("l{l_idx}_pw2_gauge")];'
                            ),
                        ]
                    )
                    in_x = f"l{l_idx}_pw2_gauge"
                mil_lines.extend(
                    [
                        (
                            f"        tensor<fp16, [64, 64, 1, 1]> {op}_w = constexpr_lut_to_dense("
                            f"indices=tensor<uint4, [64, 64, 1, 1]>"
                            f'(BLOBFILE(path=string("{bf}"), offset=uint64({offs[1]}))), '
                            f"lut=tensor<fp16, [1, 2, 1, 1, 16, 1]>"
                            f'(BLOBFILE(path=string("{bf}"), offset=uint64({offs[2]}))))'
                            f'[name=string("{op}_w")];'
                        ),
                        (
                            f"        tensor<fp16, [1, 64, 1, {cap}]> {op} = "
                            f'conv(weight={op}_w, x={in_x})[name=string("{op}")];'
                        ),
                    ]
                )
            mil_lines.extend(
                [
                    (
                        f"        tensor<fp16, [1, 4, {cap}, {cap}]> l{l_idx}_scores = "
                        f'add(x={cur}, y=attn_mask)[name=string("l{l_idx}_scores")];'
                    ),
                    (
                        f"        tensor<fp16, [1, 4, {cap}, {cap}]> l{l_idx}_probs = "
                        f'softmax(x=l{l_idx}_scores)[name=string("l{l_idx}_probs")];'
                    ),
                ]
            )
        emit_norm("enc_final_norm", cur)
        mil_lines.append(
            f"        tensor<fp16, [1, 64, 1, {cap}]> enc_final_masked = "
            f'mul(x=enc_final_norm_out, y=valid_mask)[name=string("enc_final_masked")];'
        )
        mil_lines.append("    } -> (enc_final_masked);")
    mil_lines.append("}")
    (enc_dir / "model.mil").write_text("\n".join(mil_lines) + "\n", encoding="utf-8")

    man = write_cohere_bundle_manifest(bundle, precision="q4")
    assert man["encoder_layout"] == "dual_bucket" and man["stages"] == 1 and man["buckets"] == [32, 112]
    verify_cohere_bundle_manifest(bundle, expected_precision="q4")
    mil_rep = audit_coreml_bundle_mil(bundle)
    assert mil_rep["models_audited"] == ["encoder.mlmodelc"]

    rep = verify_cohere_bundle(bundle, verify_sha256=True)
    assert rep["passed"] is True
    assert rep["buckets"] == [32, 112]
    assert rep["cpu_head"]["schema_version"] == "cohere_cpu_head_v3"
    assert rep["cpu_head"]["matrix4_count"] == 7
    assert rep["cpu_head"]["matrix8_count"] == 1
    assert set(rep["stages"]) == {"encoder.mlmodelc[t32]", "encoder.mlmodelc[t112]"}

    # 3. Fail-closed Q4_b64 invariants: forbidden nibble 0 (-8) and negative scale must fail.
    bad_q4 = dict(cpu_tensors)
    bad_q4["dec.0.self.o.q4"] = bad_q4["dec.0.self.o.q4"].copy()
    bad_q4["dec.0.self.o.q4"][0, 0] = np.uint8(0x80)
    save_file(bad_q4, str(bundle / "cpu_head.safetensors"), metadata=v3_meta)
    with pytest.raises(ValueError, match="forbidden nibble 0"):
        verify_cohere_bundle(bundle, verify_sha256=False)

    bad_s4 = dict(cpu_tensors)
    bad_s4["dec.0.self.o.s4"] = bad_s4["dec.0.self.o.s4"].copy()
    bad_s4["dec.0.self.o.s4"][0, 0] = np.float16(-0.1)
    save_file(bad_s4, str(bundle / "cpu_head.safetensors"), metadata=v3_meta)
    with pytest.raises(ValueError, match="negative scale"):
        verify_cohere_bundle(bundle, verify_sha256=False)

    # 4. --multifunction requires >= 2 distinct buckets.
    with pytest.raises(ValueError, match="--multifunction requires at least 2"):
        run_cohere_pipeline(root, buckets=(112,), multifunction=True, dry_run=True)


def test_cohere_v3_hybrid_keep_ffn_down_i8_and_double_quant_guard(tmp_path: Path) -> None:
    """Verifies Luoke-inspired v3_hybrid (keep_ffn_down_i8) export + verify + fail-closed double-quant guard."""
    from safetensors import safe_open

    from ane_weights.cohere.pipeline import audit_cohere_cpu_head_v2
    from ane_weights.cohere.spec import (
        DecoderQ4Policy,
        expected_cpu_head_v3_hybrid_keys,
        resolve_decoder_q4_policy,
    )

    assert resolve_decoder_q4_policy(decoder_q4=False) is DecoderQ4Policy.NONE
    assert resolve_decoder_q4_policy(decoder_q4=True) is DecoderQ4Policy.ALL
    assert resolve_decoder_q4_policy(decoder_q4_policy="keep_ffn_down_i8") is DecoderQ4Policy.KEEP_FFN_DOWN_I8
    with pytest.raises(ValueError, match="Conflicting decoder_q4=True"):
        resolve_decoder_q4_policy(decoder_q4=True, decoder_q4_policy="none")
    with pytest.raises(ValueError, match="is not a valid DecoderQ4Policy"):
        resolve_decoder_q4_policy(decoder_q4_policy="bogus_policy")

    exporter = load_exporter_module()

    with pytest.raises(ValueError, match="Refusing to quantize integer/pre-quantized tensor"):
        exporter.quantize_matrix8_i8(np.ones((4, 64), dtype=np.int8))
    with pytest.raises(ValueError, match="Refusing to quantize integer/pre-quantized tensor"):
        exporter.quantize_matrix4_b64(np.ones((4, 64), dtype=np.uint8))

    rng = np.random.default_rng(20261218)
    model_dir = tmp_path / "hybrid_src"
    model_dir.mkdir()
    hf_cfg = {
        "model_type": "cohere_asr_v2",
        "encoder_config": {
            "hidden_size": 64,
            "num_hidden_layers": 2,
            "num_attention_heads": 4,
            "intermediate_size": 128,
            "conv_kernel_size": 5,
            "subsampling_factor": 8,
            "subsampling_conv_channels": 16,
            "num_mel_bins": 16,
            "rms_norm_eps": 2.44140625e-10,
            "rope_parameters": {"rope_theta": 10000.0},
        },
        "decoder_config": {
            "vocab_size": 64,
            "hidden_size": 64,
            "num_hidden_layers": 1,
            "num_attention_heads": 4,
            "num_key_value_heads": 2,
            "head_dim": 16,
            "intermediate_size": 128,
        },
        "alignment_head_config": {
            "word_timestamp_layer": 1,
            "vocab_size": 48,
            "word_boundary_layer": 1,
            "hidden_size": 16,
            "kernel_size": 3,
            "word_boundary_dilations": [1],
        },
    }
    (model_dir / "config.json").write_text(json.dumps(hf_cfg), encoding="utf-8")
    required_controls = [
        "\u2581",
        "<|startofcontext|>",
        "<|startoftranscript|>",
        "<|endoftext|>",
        "<|nospeech|>",
        "<|pnc|>",
        "<|nopnc|>",
        "<|clean|>",
        "<|verbatim|>",
        "<|unklang|>",
        *(f"<|{lang}|>" for lang in sorted(COHERE_SUPPORTED_LANGUAGES)),
    ]
    vocab = {f"tok_{i}": i for i in range(64)}
    for idx, tok in enumerate(required_controls):
        vocab.pop(f"tok_{idx}")
        vocab[tok] = idx
    for i in range(48, 56):
        vocab.pop(f"tok_{i}")
        vocab[f"<|spltoken{i}|>"] = i
    (model_dir / "tokenizer.json").write_text(
        json.dumps({"model": {"vocab": vocab}, "added_tokens": []}), encoding="utf-8"
    )
    emb = rng.normal(0.0, 0.12, size=(64, 64)).astype(np.float32)
    unused_dir = np.ones((64,), dtype=np.float32) / 8.0
    for i in range(48, 56):
        emb[i] = unused_dir * 0.04
    for idx in range(len(required_controls)):
        v = rng.normal(0.0, 0.1, size=(64,)).astype(np.float32)
        v -= np.dot(v, unused_dir) * unused_dir
        emb[idx] = v / np.linalg.norm(v) * 0.35

    weights: dict[str, np.ndarray] = {
        "preprocessor.featurizer.fb": np.ones((16, 17), dtype=np.float32),
        "preprocessor.featurizer.window": np.ones((32,), dtype=np.float32),
        "encoder.pre_encode.conv.0.weight": np.ones((16, 1, 3, 3), dtype=np.float32),
        "encoder.pre_encode.conv.0.bias": np.zeros((16,), dtype=np.float32),
        "encoder.pre_encode.conv.2.weight": np.ones((16, 1, 3, 3), dtype=np.float32),
        "encoder.pre_encode.conv.2.bias": np.zeros((16,), dtype=np.float32),
        "encoder.pre_encode.conv.3.weight": np.ones((16, 16, 1, 1), dtype=np.float32),
        "encoder.pre_encode.conv.3.bias": np.zeros((16,), dtype=np.float32),
        "encoder.pre_encode.conv.5.weight": np.ones((16, 1, 3, 3), dtype=np.float32),
        "encoder.pre_encode.conv.5.bias": np.zeros((16,), dtype=np.float32),
        "encoder.pre_encode.conv.6.weight": np.ones((16, 16, 1, 1), dtype=np.float32),
        "encoder.pre_encode.conv.6.bias": np.zeros((16,), dtype=np.float32),
        "encoder.pre_encode.out.weight": np.ones((64, 32), dtype=np.float32),
        "encoder.pre_encode.out.bias": np.zeros((64,), dtype=np.float32),
        "transf_decoder._decoder.embedding.token_embedding.weight": emb,
        "transf_decoder._decoder.encoder_bridge.weight": np.eye(64, dtype=np.float32),
        "transf_decoder._decoder.final_norm.weight": np.ones((64,), dtype=np.float32),
        "transf_decoder._decoder.layers.0.self_norm.weight": np.ones((64,), dtype=np.float32),
        "transf_decoder._decoder.layers.0.self_attention.q_proj.weight": rng.normal(0, 0.1, (64, 64)).astype(
            np.float32
        ),
        "transf_decoder._decoder.layers.0.self_attention.k_proj.weight": rng.normal(0, 0.1, (32, 64)).astype(
            np.float32
        ),
        "transf_decoder._decoder.layers.0.self_attention.v_proj.weight": rng.normal(0, 0.1, (32, 64)).astype(
            np.float32
        ),
        "transf_decoder._decoder.layers.0.self_attention.o_proj.weight": rng.normal(0, 0.1, (64, 64)).astype(
            np.float32
        ),
        "transf_decoder._decoder.layers.0.self_attention.q_norm.weight": np.ones((16,), dtype=np.float32),
        "transf_decoder._decoder.layers.0.self_attention.k_norm.weight": np.ones((16,), dtype=np.float32),
        "transf_decoder._decoder.layers.0.cross_norm.weight": np.ones((64,), dtype=np.float32),
        "transf_decoder._decoder.layers.0.cross_attention.q_proj.weight": rng.normal(0, 0.1, (64, 64)).astype(
            np.float32
        ),
        "transf_decoder._decoder.layers.0.cross_attention.k_proj.weight": rng.normal(0, 0.1, (64, 64)).astype(
            np.float32
        ),
        "transf_decoder._decoder.layers.0.cross_attention.v_proj.weight": rng.normal(0, 0.1, (64, 64)).astype(
            np.float32
        ),
        "transf_decoder._decoder.layers.0.cross_attention.o_proj.weight": rng.normal(0, 0.1, (64, 64)).astype(
            np.float32
        ),
        "transf_decoder._decoder.layers.0.cross_attention.q_norm.weight": np.ones((16,), dtype=np.float32),
        "transf_decoder._decoder.layers.0.cross_attention.k_norm.weight": np.ones((16,), dtype=np.float32),
        "transf_decoder._decoder.layers.0.ffn_norm.weight": np.ones((64,), dtype=np.float32),
        "transf_decoder._decoder.layers.0.ffn.gate_proj.weight": rng.normal(0, 0.1, (128, 64)).astype(np.float32),
        "transf_decoder._decoder.layers.0.ffn.up_proj.weight": rng.normal(0, 0.1, (128, 64)).astype(np.float32),
        "transf_decoder._decoder.layers.0.ffn.down_proj.weight": rng.normal(0, 0.25, (64, 128)).astype(np.float32),
    }
    save_safetensors_numpy(model_dir / "model.stock.safetensors", weights, metadata={"residual_stream_scale": "64"})
    cfg = inspect_cohere_checkpoint(model_dir).config

    out_hybrid = tmp_path / "out_hybrid"
    out_hybrid.mkdir()
    exporter.export_cpu_head_and_vocab(
        model_dir,
        weights,
        cfg,
        out_hybrid,
        source_meta={"residual_stream_scale": "64"},
        decoder_q4_policy=DecoderQ4Policy.KEEP_FFN_DOWN_I8,
    )
    meta = read_safetensors_metadata(out_hybrid / "cpu_head.safetensors")
    assert meta["schema_version"] == "cohere_cpu_head_v3_hybrid"
    assert meta["quant_format"] == "matrix4_b64_layers_matrix8_ffn_down_lm_head"

    with safe_open(out_hybrid / "cpu_head.safetensors", framework="numpy") as fh:
        assert frozenset(fh.keys()) == expected_cpu_head_v3_hybrid_keys(cfg)
        assert "dec.0.ffn.down.q" in fh.keys() and "dec.0.ffn.down.scale" in fh.keys()
        assert "dec.0.ffn.gu.q4" in fh.keys() and "dec.0.self.qkv.q4" in fh.keys()
    vocab_payload = json.loads((out_hybrid / "cohere_vocab.json").read_text(encoding="utf-8"))
    head_rep = audit_cohere_cpu_head_v2(
        out_hybrid / "cpu_head.safetensors",
        cfg,
        vocab_payload["control_ids"],
        vocab_payload["pieces"],
    )
    assert head_rep["schema_version"] == "cohere_cpu_head_v3_hybrid"
    assert head_rep["quant_format"] == "matrix4_b64_layers_matrix8_ffn_down_lm_head"
    assert head_rep["matrix4_count"] == 6
    assert head_rep["matrix8_count"] == 2


def test_audit_cohere_mlmodelc_stage_accepts_multi_output_mb_split(tmp_path: Path) -> None:
    """_audit_cohere_mlmodelc_stage parses multi-output `mb.split` MIL statements cleanly."""
    import importlib.util
    import subprocess

    from ane_weights.cohere.pipeline import audit_cohere_mlmodelc_stage

    if importlib.util.find_spec("coremltools") is None:
        pytest.skip("coremltools optional extra not installed")

    q8_path = Path(__file__).resolve().parent / "test_cohere_q8_hygiene.py"
    q8_spec = importlib.util.spec_from_file_location("cohere_q8_split_audit_helper", q8_path)
    assert q8_spec is not None and q8_spec.loader is not None
    q8_mod = importlib.util.module_from_spec(q8_spec)
    q8_spec.loader.exec_module(q8_mod)

    exporter = q8_mod._load_cohere_exporter()
    cfg, weights = q8_mod._make_1l_cohere_weights(enc_hidden=256, enc_heads=2, enc_ffn=512)
    fp16_m = exporter.build_stage_mil_program(
        weights,
        cfg,
        layer_start=0,
        layer_end=1,
        t_frames=32,
        include_final_norm=True,
        include_attn_mask=True,
        single_output=True,
        use_split=True,
    )
    comp = exporter.compress_cohere_encoder(fp16_m, cfg, "q8", layer_start=0, layer_end=1)
    pkg = tmp_path / "split_stage.mlpackage"
    comp.save(str(pkg))
    subprocess.run(["xcrun", "coremlcompiler", "compile", str(pkg), str(tmp_path)], check=True)
    rep = audit_cohere_mlmodelc_stage(
        tmp_path / "split_stage.mlmodelc",
        cfg,
        layer_start=0,
        layer_end=1,
        t_cap=32,
        is_last_stage=True,
    )
    assert rep["swiglu_gauged_ops"] == 2
    assert rep["pw2_gauged_ops"] == 1


def test_matrix8_zero_materialization_vitality_and_l1_bitset_q4_lut_packer() -> None:
    """validate_matrix8_control_token_vitality matches dense float32 vitality and _pack_q4_lut_tensor handles +-0."""
    from ane_weights.cohere.spec import (
        COHERE_TRAINED_CONTROL_TOKENS,
        validate_control_token_vitality,
        validate_matrix8_control_token_vitality,
    )

    exporter = load_exporter_module()
    rng = np.random.default_rng(20261224)
    n_vocab, d_hid = 96, 32
    emb = rng.normal(0.0, 0.12, size=(n_vocab, d_hid)).astype(np.float32)
    unused_dir = np.ones(d_hid, dtype=np.float32) / np.sqrt(float(d_hid))
    pieces = [f"tok_{i}" for i in range(n_vocab)]
    for i in range(72, 84):
        pieces[i] = f"<|spltoken{i}|>"
        emb[i] = unused_dir * np.float32(0.03)
    control_ids: dict[str, int] = {}
    for idx, tok in enumerate(COHERE_TRAINED_CONTROL_TOKENS):
        control_ids[tok] = idx
        pieces[idx] = tok
        v = rng.normal(0.0, 0.2, size=(d_hid,)).astype(np.float32)
        v -= np.dot(v, unused_dir) * unused_dir
        emb[idx] = (v / np.linalg.norm(v)) * np.float32(0.45)

    lm_q, lm_scale = exporter.quantize_matrix8_i8(emb)
    sp_ids = np.array(sorted(control_ids.values()), dtype=np.uint16)
    sp_vecs = emb[sp_ids].copy()
    dense_emb = lm_q.astype(np.float32) * lm_scale[:, None]
    dense_emb[sp_ids] = sp_vecs

    vit_dense = validate_control_token_vitality(dense_emb, control_ids, pieces=pieces)
    vit_mat8 = validate_matrix8_control_token_vitality(lm_q, lm_scale, sp_ids, sp_vecs, control_ids, pieces=pieces)
    assert vit_mat8 == vit_dense

    bad_sp_vecs = sp_vecs.copy()
    bad_sp_vecs[0] = unused_dir * np.float32(0.45)
    with pytest.raises(ValueError, match="aligned with unused"):
        validate_matrix8_control_token_vitality(lm_q, lm_scale, sp_ids, bad_sp_vecs, control_ids, pieces=pieces)

    # L1-resident uint16 Q4 LUT packer canonicalizes -0.0/+0.0, round-trips via _PackedQ4Weights, and rejects >16.
    palette = np.linspace(-1.5, 1.5, 12, dtype=np.float16)
    palette[5] = np.float16(0.0)
    w_f16 = rng.choice(palette, size=(64, 32))
    w_f16[0, 0] = np.float16(-0.0)
    w_f16[0, 1] = np.float16(+0.0)
    w_f16[32:, :] = np.float16(-0.25)
    assert exporter.is_pre_palettized_q4(w_f16, group_size=32, n_centroids=16) is True
    store = exporter.PackedQ4Weights()
    store.set_packed("op0", w_f16, group_size=32, n_centroids=16)
    lut_u, idx_u = store.unpack_lut_and_indices("op0")
    for gi in range(2):
        ref_lut, ref_idx = exporter.exact_q4_lut_fn(w_f16[gi * 32 : (gi + 1) * 32])
        np.testing.assert_array_equal(lut_u[gi], ref_lut)
        np.testing.assert_array_equal(idx_u[gi], ref_idx)
    roundtrip = store["op0"]
    np.testing.assert_array_equal(roundtrip, np.where(w_f16 == np.float16(0.0), np.float16(0.0), w_f16))

    too_many = np.tile(np.linspace(-1.0, 1.0, 17, dtype=np.float16), 64)[: 32 * 32].reshape(32, 32)
    with pytest.raises(RuntimeError, match="exceeded 16 FP16 centroids"):
        exporter.pack_q4_lut_tensor(too_many, group_size=32, n_centroids=16)
    nan_w = w_f16.copy()
    nan_w[0, 0] = np.float16(np.nan)
    with pytest.raises(ValueError, match="NaN"):
        exporter.pack_q4_lut_tensor(nan_w, group_size=32, n_centroids=16)


def test_audit_and_quant_pack_import_without_torch_or_coremltools() -> None:
    """Slim seams `cohere.audit` and `cohere.quant_pack` import cleanly with zero heavy ML deps."""
    import subprocess
    import sys

    code = (
        "import sys; "
        "import ane_weights.cohere.audit as a; "
        "import ane_weights.cohere.quant_pack as q; "
        "assert 'torch' not in sys.modules and 'coremltools' not in sys.modules; "
        "assert callable(a.verify_cohere_bundle) and callable(q.quantize_matrix4_b64)"
    )
    res = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert res.returncode == 0, f"stderr={res.stderr}"


def test_p05_gate_evidence_fsm_and_release_allowed(tmp_path: Path) -> None:
    """EVAL_SKIPPED never grants GATED_PASS / release evidence; release_allowed requires both True."""
    from ane_weights.cohere.pipeline import (
        CoherePipelineEffect,
        CoherePipelineEvent,
        CoherePipelineState,
        GateEvidence,
        cohere_pipeline_step,
        publish_verified,
        release_allowed,
    )

    nxt, eff = cohere_pipeline_step(CoherePipelineState.EXPORTED, CoherePipelineEvent.EVAL_SKIPPED)
    assert nxt is CoherePipelineState.LOCAL_UNVERIFIED
    assert eff is CoherePipelineEffect.PROMOTE_LOCAL_UNVERIFIED
    assert nxt is not CoherePipelineState.GATED_PASS
    assert eff is not CoherePipelineEffect.PROMOTE_STAGED_BUNDLE

    nxt_ok, eff_ok = cohere_pipeline_step(CoherePipelineState.EXPORTED, CoherePipelineEvent.GATES_PASSED)
    assert nxt_ok is CoherePipelineState.GATED_PASS
    assert eff_ok is CoherePipelineEffect.PROMOTE_STAGED_BUNDLE

    for q, lat, expected in (
        (True, True, True),
        (True, None, False),
        (None, True, False),
        (None, None, False),
        (True, False, False),
        (False, True, False),
        (False, False, False),
    ):
        ev = GateEvidence(quality=q, latency=lat, bundle_sha256="a" * 64, evidence_dir=tmp_path)
        assert release_allowed(ev) is expected
        if not expected:
            with pytest.raises(PermissionError, match="Release publication refused"):
                publish_verified(tmp_path / "stage", tmp_path / "dst", ev)


def test_p05_atomic_promote_dir_swap_excl_and_postcommit_gc(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Atomic directory promotion swaps via renameatx_np(RENAME_SWAP), preserves destination on failure,
    and distinguishes post-commit GC failure from publication failure."""
    import errno
    import os
    import shutil
    import sys

    from ane_weights.cohere import pipeline as cohere_pipeline

    # 1. Fresh destination uses exclusive rename (no backup dir).
    stage1 = tmp_path / "stage1"
    stage1.mkdir()
    (stage1 / "marker.txt").write_text("v1", encoding="utf-8")
    dst = tmp_path / "live_bundle"
    res1 = cohere_pipeline._atomic_promote_dir(stage1, dst)
    assert res1["committed"] is True
    assert res1["cleanup_error"] is None
    assert (dst / "marker.txt").read_text(encoding="utf-8") == "v1"
    assert not stage1.exists()

    # 2. Existing destination swaps atomically (macOS RENAME_SWAP) and cleans old directory.
    if sys.platform == "darwin":
        stage2 = tmp_path / "stage2"
        stage2.mkdir()
        (stage2 / "marker.txt").write_text("v2", encoding="utf-8")
        res2 = cohere_pipeline._atomic_promote_dir(stage2, dst)
        assert res2["committed"] is True
        assert res2["method"] == "renameatx_np_swap"
        assert res2["cleanup_error"] is None
        assert (dst / "marker.txt").read_text(encoding="utf-8") == "v2"
        assert not stage2.exists()

        # 3. Post-commit GC failure MUST report committed=True with cleanup_error, NEVER raise publish failure.
        stage3 = tmp_path / "stage3"
        stage3.mkdir()
        (stage3 / "marker.txt").write_text("v3", encoding="utf-8")

        def _fail_rmtree(_path: object) -> None:
            raise PermissionError("simulated GC failure")

        monkeypatch.setattr(shutil, "rmtree", _fail_rmtree)
        res3 = cohere_pipeline._atomic_promote_dir(stage3, dst)
        monkeypatch.undo()
        assert res3["committed"] is True
        assert res3["method"] == "renameatx_np_swap"
        assert res3["cleanup_error"] is not None and "PermissionError" in res3["cleanup_error"]
        assert (dst / "marker.txt").read_text(encoding="utf-8") == "v3"
        assert (stage3 / "marker.txt").read_text(encoding="utf-8") == "v2"
        shutil.rmtree(stage3)

    # 4. Cross-volume mismatch fails loudly with EXDEV and leaves destination intact.
    stage4 = tmp_path / "stage4"
    stage4.mkdir()
    (stage4 / "marker.txt").write_text("v4", encoding="utf-8")
    real_lstat = os.lstat

    class _FakeStat:
        def __init__(self, dev: int) -> None:
            self.st_dev = dev

    def _fake_lstat(path: object) -> object:
        if Path(str(path)) == stage4:
            return _FakeStat(999999)
        return real_lstat(path)

    monkeypatch.setattr(os, "lstat", _fake_lstat)
    with pytest.raises(OSError) as exc_info:
        cohere_pipeline._atomic_promote_dir(stage4, dst)
    assert exc_info.value.errno == errno.EXDEV
    assert (dst / "marker.txt").read_text(encoding="utf-8") == "v3"


def test_p05_durable_evidence_and_manifest_rejection(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Gate artifacts remain readable outside deleted temp staging; manifest update rejects missing/malformed."""
    import subprocess
    from types import SimpleNamespace

    from ane_weights import asr_metrics as am
    from ane_weights.cohere import pipeline as cohere_pipeline
    from ane_weights.cohere.hf_bundle import verify_cohere_bundle_manifest

    # 1. _record_file_in_bundle_manifest rejects missing, duplicate-key, and malformed manifests loudly.
    bad_dir = tmp_path / "bad_manifest"
    bad_dir.mkdir()
    rep_file = bad_dir / "cohere_pipeline_report.json"
    rep_file.write_text('{"ok": true}\n', encoding="utf-8")
    with pytest.raises(FileNotFoundError, match="missing or invalid bundle_manifest.json"):
        record_file_in_bundle_manifest(bad_dir, rep_file)

    man_path = bad_dir / "bundle_manifest.json"
    man_path.write_text('{"schema_version": 1, "files": []}\n', encoding="utf-8")
    with pytest.raises(ValueError, match="missing or malformed 'files'"):
        record_file_in_bundle_manifest(bad_dir, rep_file)

    man_path.write_text('{"schema_version": 1, "schema_version": 1, "files": {}}\n', encoding="utf-8")
    with pytest.raises(ValueError, match="duplicate JSON key"):
        record_file_in_bundle_manifest(bad_dir, rep_file)

    # 2. Full pipeline run with both quality + bench retains durable readable evidence after staging cleanup.
    model_dir = _make_minimal_cohere_checkpoint_dir(tmp_path / "ev_model", filename="model.stock.safetensors")
    out_bundle = tmp_path / "coreml_q4"

    def _fake_export(_m_dir: Path, st_bundle: Path, **_kwargs: object) -> dict[str, object]:
        _make_synthetic_cohere_bundle(st_bundle.parent, precision="q4", buckets=(112,), write_fp8_scales=False)
        return {"precision": "q4"}

    row = am.score_row(
        {"id": "c0", "category": "clean", "wav": "/t/a.wav", "ref": "hello world today"},
        {
            "wav": "/t/a.wav",
            "text": "hello world today",
            "eval_count": 1,
            "encoder_ms": 4.0,
            "total_ms": 6.0,
            "audio_s": 1.0,
            "duty_pct": 0.4,
        },
    )
    good_q = am.summarize([row])

    def _fake_sub(cmd: list[str], **kwargs: object) -> subprocess.CompletedProcess[str]:
        assert "timeout" in kwargs and float(kwargs["timeout"]) > 0.0
        out_path = Path(cmd[cmd.index("--json") + 1])
        out_path.parent.mkdir(parents=True, exist_ok=True)
        if "--configs" in cmd:
            cfg = cmd[cmd.index("--configs") + 1]
            out_path.write_text(json.dumps({cfg: good_q}), encoding="utf-8")
        else:
            out_path.write_text(
                json.dumps({"clips": {"short_en": {"total_ms": 10.0, "encoder_ms": 4.0, "exact_window_hits": 0}}}),
                encoding="utf-8",
            )
        return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

    monkeypatch.setattr(
        cohere_pipeline,
        "load_exporter_module",
        lambda: SimpleNamespace(export_cohere_bundle=_fake_export, GptqMomentMode=lambda m: f"mode:{m}"),
    )
    monkeypatch.setattr(subprocess, "run", _fake_sub)

    rep = run_cohere_pipeline(
        model_dir,
        out_bundle,
        precision="q4",
        buckets=(112,),
        allow_missing_fp8_scales=True,
        eval_stream_bin=tmp_path / "eval-stream",
        bench_bin=tmp_path / "ane-dictate",
    )
    assert rep["passed"] is True
    assert rep["promoted"] is True
    assert rep["release_allowed"] is True
    assert rep["local_unverified"] is False
    assert rep["fsm"]["state"] == "gated_pass"
    ev_dir = Path(rep["evidence_dir"])
    assert ev_dir.is_dir()
    assert not ev_dir.is_relative_to(out_bundle)
    q_path = Path(rep["gates"]["quality"]["report_path"])
    b_path = Path(rep["gates"]["bench"]["report_path"])
    assert q_path.is_file() and q_path.is_relative_to(ev_dir)
    assert b_path.is_file() and b_path.is_relative_to(ev_dir)
    assert (ev_dir / "pipeline_report.json").is_file()
    # Final manifest strictly matches every bundle-interior file including cohere_pipeline_report.json.
    verify_cohere_bundle_manifest(out_bundle, expected_precision="q4")


def test_p05_subprocess_timeout_and_malformed_reports(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Real subprocess timeout triggers process-group cleanup; malformed/empty reports fail closed."""
    import subprocess
    import sys

    from ane_weights.cohere import pipeline as cohere_pipeline

    # 1. Real child process sleeping past timeout returns timed_out=True, passed=False.
    with pytest.raises(subprocess.TimeoutExpired):
        cohere_pipeline._run_subprocess_with_timeout(
            [sys.executable, "-c", "import time; time.sleep(30)"],
            timeout_s=0.25,
        )

    # 2. Malformed quality JSON fails loudly.
    def _bad_q_json(cmd: list[str], **_kwargs: object) -> subprocess.CompletedProcess[str]:
        out_path = Path(cmd[cmd.index("--json") + 1])
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text("{not valid json", encoding="utf-8")
        return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

    monkeypatch.setattr(subprocess, "run", _bad_q_json)
    with pytest.raises(ValueError, match="malformed quality report"):
        run_quality_and_bench_gates(
            staging_model_root=tmp_path,
            precision="q4",
            eval_stream_bin=tmp_path / "eval-stream",
            bench_bin=None,
            baseline_quality_json=None,
            baseline_bench_json=None,
            lang="en",
            snr_sweep=False,
            eval_mode="batch",
            artifacts_dir=tmp_path / "art_bad_q",
        )

    # 3. Empty/missing clips bench JSON fails gate.
    def _empty_b_json(cmd: list[str], **_kwargs: object) -> subprocess.CompletedProcess[str]:
        out_path = Path(cmd[cmd.index("--json") + 1])
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps({"clips": {}}), encoding="utf-8")
        return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

    monkeypatch.setattr(subprocess, "run", _empty_b_json)
    b_passed, b_rep = run_quality_and_bench_gates(
        staging_model_root=tmp_path,
        precision="q4",
        eval_stream_bin=None,
        bench_bin=tmp_path / "ane-dictate",
        baseline_quality_json=None,
        baseline_bench_json=None,
        lang="en",
        snr_sweep=False,
        eval_mode="batch",
        artifacts_dir=tmp_path / "art_empty_b",
    )
    assert b_passed is False
    assert b_rep["bench"]["passed"] is False


def test_p06_honest_latency_bench_and_pipeline_gate(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """P0.6: uncached bench rejects hits/zero-encoder/nonfinite JSON; pipeline enforces --max-regression-pct 8."""
    import importlib.util
    import subprocess
    import sys

    bench_path = Path(__file__).resolve().parents[2] / "bench" / "latency.py"
    spec = importlib.util.spec_from_file_location("silba_bench_latency_test", bench_path)
    assert spec is not None and spec.loader is not None
    bench_mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(bench_mod)

    valid_serial = {
        "mode": "serial",
        "clips": 1,
        "pieces": 1,
        "repeat": 2,
        "warmup": 1,
        "total_audio_sec": 4.0,
        "total_words": 12,
        "wall_sec": 0.2,
        "steady_state_rtfx": 20.0,
        "words_per_sec": 60.0,
        "frontend_ms": 2.0,
        "encoder_ms": 30.0,
        "decoder_ms": 40.0,
        "p50_ms": 36.0,
        "p99_ms": 38.0,
        "min_ms": 34.0,
        "max_ms": 38.0,
        "exact_window_hits": 0,
    }
    parsed = bench_mod.parse_serial_bench_json(json.dumps(valid_serial), runs=2, voiced=True)
    assert parsed["exact_window_hits"] == 0
    assert parsed["encoder"] == pytest.approx(15.0)
    assert parsed["total"] == pytest.approx(36.0)

    # Voiced clip with exact_window_hits > 0 fails loudly in uncached serial mode.
    cached_serial = dict(valid_serial, exact_window_hits=1)
    with pytest.raises(ValueError, match="exact_window_hits=1"):
        bench_mod.parse_serial_bench_json(json.dumps(cached_serial), runs=2, voiced=True)

    # Voiced clip with encoder_ms == 0 fails loudly in uncached serial mode.
    zero_enc_serial = dict(valid_serial, encoder_ms=0.0)
    with pytest.raises(ValueError, match="encoder_ms=0.0"):
        bench_mod.parse_serial_bench_json(json.dumps(zero_enc_serial), runs=2, voiced=True)

    # Non-finite JSON constant fails loudly.
    with pytest.raises(ValueError, match="non-finite"):
        bench_mod.parse_serial_bench_json(
            json.dumps(dict(valid_serial, encoder_ms="PLACEHOLDER")).replace('"PLACEHOLDER"', "NaN"),
            runs=2,
            voiced=True,
        )

    # Empty stdout fails loudly.
    with pytest.raises(ValueError, match="empty output"):
        bench_mod.parse_serial_bench_json("", runs=2, voiced=True)

    # Daemon mode uncached check rejects exact_window_hits > 0 and voiced encoder_ms == 0.
    daemon_ok = {
        "audio_s": 2.0,
        "frontend": 1.0,
        "encoder": 10.0,
        "decoder": 12.0,
        "total": 23.0,
        "load_ms": 100.0,
        "peak_mb": 200.0,
        "rss_mb": 180.0,
        "exact_window_hits": 2,
    }
    bench_mod.validate_daemon_metrics(daemon_ok, voiced=True, require_uncached=False)
    with pytest.raises(ValueError, match="exact_window_hits=2"):
        bench_mod.validate_daemon_metrics(daemon_ok, voiced=True, require_uncached=True)
    with pytest.raises(ValueError, match="encoder_ms=0.0"):
        bench_mod.validate_daemon_metrics(
            dict(daemon_ok, exact_window_hits=0, encoder=0.0), voiced=True, require_uncached=True
        )

    # find_regressions refuses comparing serial run against daemon baseline.
    reasons = bench_mod.find_regressions(
        {"backend": "cohere-coreml", "precision": "q4", "mode": "serial", "clips": {"short_en": {"total_ms": 10.0}}},
        {"backend": "cohere-coreml", "precision": "q4", "mode": "daemon", "clips": {"short_en": {"total_ms": 10.0}}},
        2.0,
    )
    assert any("mode" in r for r in reasons)

    # pipeline.py passes --mode serial and --max-regression-pct 8 and rejects malformed/cached bench JSON.
    seen_cmds: list[list[str]] = []

    def _capture_good_bench(cmd: list[str], **_kwargs: object) -> subprocess.CompletedProcess[str]:
        seen_cmds.append(list(cmd))
        out_path = Path(cmd[cmd.index("--json") + 1])
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(
            json.dumps(
                {
                    "mode": "serial",
                    "clips": {"short_en": {"total_ms": 20.0, "encoder_ms": 8.0, "exact_window_hits": 0}},
                }
            ),
            encoding="utf-8",
        )
        return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

    baseline_path = tmp_path / "base_bench.json"
    baseline_path.write_text(
        json.dumps({"mode": "serial", "clips": {"short_en": {"total_ms": 20.0}}}),
        encoding="utf-8",
    )
    monkeypatch.setattr(subprocess, "run", _capture_good_bench)
    ok, rep = run_quality_and_bench_gates(
        staging_model_root=tmp_path,
        precision="q4",
        eval_stream_bin=None,
        bench_bin=tmp_path / "ane-dictate",
        baseline_quality_json=None,
        baseline_bench_json=baseline_path,
        lang="en",
        snr_sweep=False,
        eval_mode="batch",
        artifacts_dir=tmp_path / "art_good_b",
    )
    assert ok is True and rep["bench"]["passed"] is True
    assert seen_cmds and seen_cmds[0][seen_cmds[0].index("--mode") + 1] == "serial"
    assert seen_cmds[0][seen_cmds[0].index("--max-regression-pct") + 1] == "8"

    # Malformed bench JSON fails loudly even when exit code is 0.
    def _bad_b_json(cmd: list[str], **_kwargs: object) -> subprocess.CompletedProcess[str]:
        out_path = Path(cmd[cmd.index("--json") + 1])
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text("{corrupt", encoding="utf-8")
        return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

    monkeypatch.setattr(subprocess, "run", _bad_b_json)
    with pytest.raises(ValueError, match="malformed bench report"):
        run_quality_and_bench_gates(
            staging_model_root=tmp_path,
            precision="q4",
            eval_stream_bin=None,
            bench_bin=tmp_path / "ane-dictate",
            baseline_quality_json=None,
            baseline_bench_json=None,
            lang="en",
            snr_sweep=False,
            eval_mode="batch",
            artifacts_dir=tmp_path / "art_bad_b",
        )

    # Cached bench JSON (exact_window_hits > 0) fails loudly even when exit code is 0.
    def _cached_b_json(cmd: list[str], **_kwargs: object) -> subprocess.CompletedProcess[str]:
        out_path = Path(cmd[cmd.index("--json") + 1])
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(
            json.dumps(
                {
                    "mode": "serial",
                    "clips": {"short_en": {"total_ms": 20.0, "encoder_ms": 8.0, "exact_window_hits": 2}},
                }
            ),
            encoding="utf-8",
        )
        return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

    monkeypatch.setattr(subprocess, "run", _cached_b_json)
    with pytest.raises(ValueError, match="exact_window_hits=2"):
        run_quality_and_bench_gates(
            staging_model_root=tmp_path,
            precision="q4",
            eval_stream_bin=None,
            bench_bin=tmp_path / "ane-dictate",
            baseline_quality_json=None,
            baseline_bench_json=None,
            lang="en",
            snr_sweep=False,
            eval_mode="batch",
            artifacts_dir=tmp_path / "art_cached_b",
        )

    # Missing total_ms fails loudly even when exit code is 0.
    def _missing_total_b_json(cmd: list[str], **_kwargs: object) -> subprocess.CompletedProcess[str]:
        out_path = Path(cmd[cmd.index("--json") + 1])
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(
            json.dumps({"mode": "serial", "clips": {"short_en": {"encoder_ms": 8.0}}}),
            encoding="utf-8",
        )
        return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

    monkeypatch.setattr(subprocess, "run", _missing_total_b_json)
    with pytest.raises(ValueError, match="invalid total_ms"):
        run_quality_and_bench_gates(
            staging_model_root=tmp_path,
            precision="q4",
            eval_stream_bin=None,
            bench_bin=tmp_path / "ane-dictate",
            baseline_quality_json=None,
            baseline_bench_json=None,
            lang="en",
            snr_sweep=False,
            eval_mode="batch",
            artifacts_dir=tmp_path / "art_nototal_b",
        )
    assert sys.executable


def test_shipping_pipeline_forbids_w1_and_w2_encoder_tiers() -> None:
    """Shipping cohere-pipeline must reject sub-4-bit W1_LUT/W2_LUT encoder tiers in favor of W4_LUT GPTQ."""
    from ane_weights.cohere.pipeline import _enforce_shipping_encoder_tiers

    _enforce_shipping_encoder_tiers({"mac_law": {"tier_counts": {"w4_lut": 335, "w2_lut": 0, "w1_lut": 0}}})
    with pytest.raises(ValueError, match=r"W1_LUT=1, W2_LUT=0"):
        _enforce_shipping_encoder_tiers({"mac_law": {"tier_counts": {"w4_lut": 200, "w2_lut": 0, "w1_lut": 1}}})
    with pytest.raises(ValueError, match=r"W1_LUT=0, W2_LUT=1"):
        _enforce_shipping_encoder_tiers({"mac_law": {"tier_counts": {"w4_lut": 200, "w2_lut": 1, "w1_lut": 0}}})
