"""CPU Matrix8/Matrix4 decoder head, vocab export, and derived-head reconciliation for Cohere 2.0.

Zero `torch` or `coremltools` dependencies so `cpu_head.safetensors` / `cohere_vocab.json` export and
reconciliation run cleanly from the wheel without pulling in CoreML conversion tools.
"""

from __future__ import annotations

import json
import mmap
import os
import shutil
import tempfile
from collections.abc import Mapping, Sequence
from pathlib import Path

import numpy as np

from ane_weights.cohere.hf_bundle import is_valid_sha256_hex
from ane_weights.cohere.quant_pack import (
    dequantize_matrix1_b64,
    dequantize_matrix4_b64,
    quantize_matrix1_b64,
    quantize_matrix4_b64,
    quantize_matrix8_i8,
)
from ane_weights.cohere.spec import (
    COHERE_DECODER_W1A5_SITES,
    COHERE_SPECIAL_EMBED_OVERRIDE_TOKENS,
    DECODER_SWIGLU_GAUGE,
    CohereConfig,
    DecoderQ4Policy,
    ane_rmsnorm_exponent_gauge,
    cohere_ane_residual_scale,
    cpu_head_schema_for_policy,
    decoder_q4_policy_for_schema,
    expected_cpu_head_keys_for_policy,
    is_decoder_w1a5_layer,
    resolve_control_vocab,
    resolve_decoder_q4_policy,
    validate_control_token_vitality,
)
from ane_weights.safetensors_io import (
    DERIVED_META_KEY,
    SOURCE_SHA_META_KEY,
    STAGE_META_KEY,
    open_lazy_safetensors_f32,
    read_safetensors_header,
    sha256_file,
)
from ane_weights.weight_guard_cli import run_canonical_weight_guard_gate


def export_cpu_head_and_vocab(
    model_dir: Path,
    weights: Mapping[str, np.ndarray],
    cfg: CohereConfig,
    out_dir: Path,
    source_meta: Mapping[str, str] | None = None,
    *,
    decoder_q4: bool = False,
    decoder_q4_policy: DecoderQ4Policy | str | None = None,
    skipped_encoder_layers: Sequence[int] | None = None,
    decoder_swiglu_gauge: float = DECODER_SWIGLU_GAUGE,
) -> tuple[dict[str, object], dict[str, object]]:
    """Writes `cpu_head.safetensors` (v2, v3, v3_hybrid, or v4_w1a5 + Matrix8 lm_head + FP32 special embeds)
    and `cohere_vocab.json`."""
    from safetensors.numpy import save_file

    if not (np.isfinite(decoder_swiglu_gauge) and decoder_swiglu_gauge > 0.0):
        raise ValueError(f"decoder_swiglu_gauge must be finite and > 0, got {decoder_swiglu_gauge}")
    policy = resolve_decoder_q4_policy(decoder_q4=decoder_q4, decoder_q4_policy=decoder_q4_policy)
    if "dec.lm_head.q" in weights:
        raise ValueError("Refusing to export cpu_head from an already-quantized cpu_head mapping")

    # 1. Parse tokenizer.json -> cohere_vocab.json and verify control-token vitality BEFORE exporting.
    tok_raw = json.loads((model_dir / "tokenizer.json").read_text(encoding="utf-8"))
    pieces, control_ids, special_ids = resolve_control_vocab(tok_raw, cfg.dec_vocab)

    p_dec = "transf_decoder._decoder."
    emb_w = weights[p_dec + "embedding.token_embedding.weight"]
    vitality = validate_control_token_vitality(emb_w, control_ids, pieces=pieces)

    res_scale, _ = ane_rmsnorm_exponent_gauge(cfg.rms_norm_eps, cohere_ane_residual_scale(cfg))
    cpu_tensors: dict[str, np.ndarray] = {}

    def put_matrix8(base: str, mat: np.ndarray) -> None:
        q, sc = quantize_matrix8_i8(mat)
        cpu_tensors[base + ".q"] = q
        cpu_tensors[base + ".scale"] = sc

    def put_layer_linear(base: str, mat: np.ndarray) -> None:
        _, li_str, site = base.split(".", 2)
        if (
            policy is DecoderQ4Policy.HYBRID_W1A5
            and site in COHERE_DECODER_W1A5_SITES
            and is_decoder_w1a5_layer(int(li_str), cfg.dec_layers)
        ):
            w1, s1, b1, g1 = quantize_matrix1_b64(mat)
            cpu_tensors[base + ".w1"] = w1
            cpu_tensors[base + ".s1"] = s1
            cpu_tensors[base + ".b1"] = b1
            cpu_tensors[base + ".g1"] = g1
            return
        use_q4 = (
            policy is DecoderQ4Policy.ALL
            or policy is DecoderQ4Policy.HYBRID_W1A5
            or (policy is DecoderQ4Policy.KEEP_FFN_DOWN_I8 and site != "ffn.down")
        )
        if use_q4:
            q4, s4 = quantize_matrix4_b64(mat)
            cpu_tensors[base + ".q4"] = q4
            cpu_tensors[base + ".s4"] = s4
        else:
            put_matrix8(base, mat)

    # 2. Mel filterbank [128, 257] and Hann window [400] in FP32
    fb = weights["preprocessor.featurizer.fb"].reshape(cfg.mel_bins, -1).astype(np.float32)
    win = weights["preprocessor.featurizer.window"].reshape(-1).astype(np.float32)
    cpu_tensors["mel.filters"] = np.ascontiguousarray(fb)
    cpu_tensors["mel.window"] = np.ascontiguousarray(win)

    # 3. 8x Conv2D subsampler (sub.out pre-scaled by cohere_ane_residual_scale(cfg))
    p_sub = "encoder.pre_encode."
    cpu_tensors["sub.conv0.w"] = np.ascontiguousarray(weights[p_sub + "conv.0.weight"].astype(np.float32))
    cpu_tensors["sub.conv0.b"] = np.ascontiguousarray(weights[p_sub + "conv.0.bias"].astype(np.float32))
    cpu_tensors["sub.dw1.w"] = np.ascontiguousarray(weights[p_sub + "conv.2.weight"].astype(np.float32))
    cpu_tensors["sub.dw1.b"] = np.ascontiguousarray(weights[p_sub + "conv.2.bias"].astype(np.float32))
    cpu_tensors["sub.pw1.w"] = np.ascontiguousarray(
        weights[p_sub + "conv.3.weight"].reshape(weights[p_sub + "conv.3.weight"].shape[0], -1).astype(np.float16)
    )
    cpu_tensors["sub.pw1.b"] = np.ascontiguousarray(weights[p_sub + "conv.3.bias"].astype(np.float32))
    cpu_tensors["sub.dw2.w"] = np.ascontiguousarray(weights[p_sub + "conv.5.weight"].astype(np.float32))
    cpu_tensors["sub.dw2.b"] = np.ascontiguousarray(weights[p_sub + "conv.5.bias"].astype(np.float32))
    cpu_tensors["sub.pw2.w"] = np.ascontiguousarray(
        weights[p_sub + "conv.6.weight"].reshape(weights[p_sub + "conv.6.weight"].shape[0], -1).astype(np.float16)
    )
    cpu_tensors["sub.pw2.b"] = np.ascontiguousarray(weights[p_sub + "conv.6.bias"].astype(np.float32))
    cpu_tensors["sub.out.w"] = np.ascontiguousarray((weights[p_sub + "out.weight"] * res_scale).astype(np.float16))
    cpu_tensors["sub.out.b"] = np.ascontiguousarray((weights[p_sub + "out.bias"] * res_scale).astype(np.float32))

    # 4. Pre-quantized Matrix8 GQA + SwiGLU Decoder + exact FP32 special override table (~88 KiB)
    bridge = weights[p_dec + "encoder_bridge.weight"].astype(np.float64)
    put_matrix8("dec.lm_head", emb_w)
    override_ids = sorted({control_ids[tok] for tok in COHERE_SPECIAL_EMBED_OVERRIDE_TOKENS if tok in control_ids})
    cpu_tensors["dec.embed_special.ids"] = np.ascontiguousarray(np.array(override_ids, dtype=np.uint16))
    cpu_tensors["dec.embed_special.vecs"] = np.ascontiguousarray(emb_w[override_ids].astype(np.float32))
    cpu_tensors["dec.final_norm"] = np.ascontiguousarray(weights[p_dec + "final_norm.weight"].astype(np.float32))

    for i in range(cfg.dec_layers):
        lp = f"{p_dec}layers.{i}."
        op = f"dec.{i}."
        cpu_tensors[op + "self_norm"] = np.ascontiguousarray(weights[lp + "self_norm.weight"].astype(np.float32))
        qkv = np.concatenate(
            [
                weights[lp + "self_attention.q_proj.weight"],
                weights[lp + "self_attention.k_proj.weight"],
                weights[lp + "self_attention.v_proj.weight"],
            ],
            axis=0,
        )
        put_layer_linear(op + "self.qkv", qkv)
        put_layer_linear(op + "self.o", weights[lp + "self_attention.o_proj.weight"])
        cpu_tensors[op + "self.qn"] = np.ascontiguousarray(
            weights[lp + "self_attention.q_norm.weight"].astype(np.float32)
        )
        cpu_tensors[op + "self.kn"] = np.ascontiguousarray(
            weights[lp + "self_attention.k_norm.weight"].astype(np.float32)
        )

        cpu_tensors[op + "cross_norm"] = np.ascontiguousarray(weights[lp + "cross_norm.weight"].astype(np.float32))
        put_layer_linear(op + "cross.q", weights[lp + "cross_attention.q_proj.weight"])
        ck = (weights[lp + "cross_attention.k_proj.weight"].astype(np.float64) @ bridge).astype(np.float32)
        cv = (weights[lp + "cross_attention.v_proj.weight"].astype(np.float64) @ bridge).astype(np.float32)
        put_layer_linear(op + "cross.kv", np.concatenate([ck, cv], axis=0))
        put_layer_linear(op + "cross.o", weights[lp + "cross_attention.o_proj.weight"])
        cpu_tensors[op + "cross.qn"] = np.ascontiguousarray(
            weights[lp + "cross_attention.q_norm.weight"].astype(np.float32)
        )
        cpu_tensors[op + "cross.kn"] = np.ascontiguousarray(
            weights[lp + "cross_attention.k_norm.weight"].astype(np.float32)
        )

        cpu_tensors[op + "ffn_norm"] = np.ascontiguousarray(weights[lp + "ffn_norm.weight"].astype(np.float32))
        inv_dec_gauge = np.float32(1.0 / float(decoder_swiglu_gauge))
        dec_gauge_f32 = np.float32(float(decoder_swiglu_gauge))
        gu = np.concatenate(
            [weights[lp + "ffn.gate_proj.weight"], weights[lp + "ffn.up_proj.weight"] * inv_dec_gauge], axis=0
        )
        put_layer_linear(op + "ffn.gu", gu)
        put_layer_linear(op + "ffn.down", weights[lp + "ffn.down_proj.weight"] * dec_gauge_f32)

    schema_version, quant_format = cpu_head_schema_for_policy(policy)
    expected_keys = expected_cpu_head_keys_for_policy(cfg, policy)
    actual_keys = frozenset(cpu_tensors.keys())
    if actual_keys != expected_keys:
        extra = sorted(actual_keys - expected_keys)
        missing = sorted(expected_keys - actual_keys)
        raise ValueError(
            f"{schema_version} dead-tensor allowlist gate FAILED: extra={extra[:5]}, missing={missing[:5]}"
        )

    for key, tensor in cpu_tensors.items():
        if np.issubdtype(tensor.dtype, np.floating) and not np.isfinite(tensor).all():
            raise ValueError(f"Non-finite exported CPU tensor {key}")
    head_path = out_dir / "cpu_head.safetensors"
    head_meta: dict[str, str] = {
        "model_family": "cohere_asr_v2",
        "schema_version": schema_version,
        "quant_format": quant_format,
        "ane_residual_scale": str(res_scale),
        "decoder_swiglu_gauge": str(float(decoder_swiglu_gauge)),
    }
    effective_meta = source_meta if source_meta is not None else getattr(weights, "metadata", None)
    if isinstance(effective_meta, Mapping) and DERIVED_META_KEY in effective_meta:
        head_meta[DERIVED_META_KEY] = str(effective_meta[DERIVED_META_KEY])
        if SOURCE_SHA_META_KEY in effective_meta:
            head_meta[SOURCE_SHA_META_KEY] = str(effective_meta[SOURCE_SHA_META_KEY])
        if STAGE_META_KEY in effective_meta:
            head_meta[STAGE_META_KEY] = str(effective_meta[STAGE_META_KEY])
    out_dir.mkdir(parents=True, exist_ok=True)
    tmp_head: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            dir=out_dir,
            prefix=".cpu_head.",
            suffix=".safetensors",
            delete=False,
        ) as handle:
            tmp_head = Path(handle.name)
        save_file(
            cpu_tensors,
            str(tmp_head),
            metadata=head_meta,
        )
        run_canonical_weight_guard_gate(tmp_head, ane_fp16=True, emit_receipt=False)
        os.chmod(tmp_head, 0o644)
        os.replace(tmp_head, head_path)
    except BaseException:
        if tmp_head is not None and tmp_head.exists():
            tmp_head.unlink(missing_ok=True)
        raise

    vocab_payload = {
        "model_type": "cohere_asr_v2",
        "enc_hidden": cfg.enc_hidden,
        "enc_layers": cfg.enc_layers,
        "enc_heads": cfg.enc_heads,
        "enc_ffn": cfg.enc_ffn,
        "conv_kernel": cfg.conv_kernel,
        "subsampling_factor": cfg.subsampling_factor,
        "subsampling_channels": cfg.subsampling_channels,
        "mel_bins": cfg.mel_bins,
        "ffn_residual_scale": cfg.ffn_residual_scale,
        "residual_stream_scale": cfg.residual_stream_scale,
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
        "special_ids": sorted(special_ids),
        "pieces": pieces,
    }
    if skipped_encoder_layers:
        vocab_payload["skipped_encoder_layers"] = sorted(int(i) for i in skipped_encoder_layers)
    vocab_path = out_dir / "cohere_vocab.json"
    vocab_path.write_text(json.dumps(vocab_payload, ensure_ascii=False), encoding="utf-8")
    return vocab_payload, vitality

class OverlayWeights(Mapping[str, np.ndarray]):
    """Lightweight read-only weight mapping applying in-memory FP32 deltas onto stock weights."""

    def __init__(self, base: Mapping[str, np.ndarray], overrides: Mapping[str, np.ndarray]) -> None:
        self._base = base
        self._overrides = overrides

    def __getitem__(self, key: str) -> np.ndarray:
        if key in self._overrides:
            return self._overrides[key]
        return self._base[key]

    def __iter__(self):
        return iter(self._base)

    def __len__(self) -> int:
        return len(self._base)

    def __contains__(self, key: object) -> bool:
        return key in self._overrides or key in self._base


def map_hf_decoder_key_to_cpu_head_keys(
    hf_key: str,
    cfg: CohereConfig,
    *,
    is_v3: bool = False,
    policy: DecoderQ4Policy | None = None,
) -> tuple[str, ...]:
    prefix = "transf_decoder._decoder."
    if not hf_key.startswith(prefix):
        raise ValueError(
            f"weight_edit_manifest.json modifies non-decoder tensor {hf_key!r}; "
            "cannot reconcile against unedited stock encoder export"
        )
    eff_policy = policy if policy is not None else (DecoderQ4Policy.ALL if is_v3 else DecoderQ4Policy.NONE)

    def _site_keys(li_idx: int, site_name: str) -> tuple[str, ...]:
        base = f"dec.{li_idx}.{site_name}"
        if (
            eff_policy is DecoderQ4Policy.HYBRID_W1A5
            and site_name in COHERE_DECODER_W1A5_SITES
            and is_decoder_w1a5_layer(li_idx, cfg.dec_layers)
        ):
            return (base + ".w1", base + ".s1", base + ".b1", base + ".g1")
        if (
            eff_policy is DecoderQ4Policy.ALL
            or eff_policy is DecoderQ4Policy.HYBRID_W1A5
            or (eff_policy is DecoderQ4Policy.KEEP_FFN_DOWN_I8 and site_name != "ffn.down")
        ):
            return (base + ".q4", base + ".s4")
        return (base + ".q", base + ".scale")

    sub = hf_key[len(prefix) :]
    if sub == "embedding.token_embedding.weight":
        return ("dec.lm_head.q", "dec.lm_head.scale", "dec.embed_special.vecs")
    if sub == "final_norm.weight":
        return ("dec.final_norm",)
    if sub == "encoder_bridge.weight":
        return tuple(k for i in range(cfg.dec_layers) for k in _site_keys(i, "cross.kv"))
    parts = sub.split(".")
    if len(parts) >= 4 and parts[0] == "layers" and parts[1].isdigit():
        li = int(parts[1])
        if not (0 <= li < cfg.dec_layers):
            raise ValueError(f"Decoder layer index {li} out of range [0, {cfg.dec_layers}) in {hf_key!r}")
        tail = ".".join(parts[2:])
        table: dict[str, tuple[str, ...]] = {
            "self_norm.weight": (f"dec.{li}.self_norm",),
            "self_attention.q_proj.weight": _site_keys(li, "self.qkv"),
            "self_attention.k_proj.weight": _site_keys(li, "self.qkv"),
            "self_attention.v_proj.weight": _site_keys(li, "self.qkv"),
            "self_attention.o_proj.weight": _site_keys(li, "self.o"),
            "self_attention.q_norm.weight": (f"dec.{li}.self.qn",),
            "self_attention.k_norm.weight": (f"dec.{li}.self.kn",),
            "cross_norm.weight": (f"dec.{li}.cross_norm",),
            "cross_attention.q_proj.weight": _site_keys(li, "cross.q"),
            "cross_attention.k_proj.weight": _site_keys(li, "cross.kv"),
            "cross_attention.v_proj.weight": _site_keys(li, "cross.kv"),
            "cross_attention.o_proj.weight": _site_keys(li, "cross.o"),
            "cross_attention.q_norm.weight": (f"dec.{li}.cross.qn",),
            "cross_attention.k_norm.weight": (f"dec.{li}.cross.kn",),
            "ffn_norm.weight": (f"dec.{li}.ffn_norm",),
            "ffn.gate_proj.weight": _site_keys(li, "ffn.gu"),
            "ffn.up_proj.weight": _site_keys(li, "ffn.gu"),
            "ffn.down_proj.weight": _site_keys(li, "ffn.down"),
        }
        if tail in table:
            return table[tail]
    raise ValueError(f"Unsupported decoder tensor {hf_key!r} in weight_edit_manifest.json")


def verify_and_extract_derived_head_deltas(
    stock_head_path: Path,
    cand_head: bytes | Path,
    *,
    model_dir: Path,
    cfg: CohereConfig,
    vocab_payload: Mapping[str, object],
    stock_weights: Mapping[str, np.ndarray],
    stock_sha256: str,
    stage: str,
    edited_tensors: Mapping[str, object],
) -> tuple[dict[str, np.ndarray], str, dict[str, str]]:
    """Verifies candidate derived cpu_head.safetensors byte-for-byte against stock on all unedited keys."""
    from safetensors import safe_open

    from ane_weights.cohere.audit import audit_cohere_cpu_head_v2

    owns_tmp_cand = not isinstance(cand_head, Path)
    if owns_tmp_cand:
        with tempfile.NamedTemporaryFile(suffix=".safetensors", delete=False) as tf:
            tf.write(cand_head)
            tmp_cand = Path(tf.name)
    else:
        tmp_cand = cand_head
    tmp_ref_dir: Path | None = None
    try:
        cand_hdr, cand_off = read_safetensors_header(tmp_cand)
        raw_meta = cand_hdr.get("__metadata__")
        c_meta = {str(k): str(v) for k, v in raw_meta.items()} if isinstance(raw_meta, dict) else {}
        if (
            c_meta.get(DERIVED_META_KEY) != "1"
            or c_meta.get(SOURCE_SHA_META_KEY) != stock_sha256
            or c_meta.get(STAGE_META_KEY) != stage
        ):
            raise ValueError(f"Candidate cpu_head provenance mismatch: {c_meta}")

        cand_schema = c_meta.get("schema_version", "cohere_cpu_head_v2")
        cand_policy = decoder_q4_policy_for_schema(cand_schema)
        control_ids = vocab_payload["control_ids"]
        pieces = vocab_payload["pieces"]
        if not isinstance(control_ids, Mapping) or not isinstance(pieces, Sequence):
            raise TypeError("vocab_payload must contain mapping control_ids and sequence pieces")
        audit_cohere_cpu_head_v2(tmp_cand, cfg, control_ids, pieces)

        cand_gauge = float(c_meta.get("decoder_swiglu_gauge", "1.0"))
        ref_head_path = stock_head_path
        stock_hdr, stock_off = read_safetensors_header(ref_head_path)
        stock_meta = stock_hdr.get("__metadata__") or {}
        stock_gauge = float(stock_meta.get("decoder_swiglu_gauge", "1.0"))
        if stock_meta.get("schema_version") != cand_schema or stock_gauge != cand_gauge:
            tmp_ref_dir = Path(tempfile.mkdtemp(prefix="cohere_stock_ref_"))
            export_cpu_head_and_vocab(
                model_dir,
                stock_weights,
                cfg,
                tmp_ref_dir,
                decoder_q4_policy=cand_policy,
                decoder_swiglu_gauge=cand_gauge,
            )
            ref_head_path = tmp_ref_dir / "cpu_head.safetensors"
            stock_hdr, stock_off = read_safetensors_header(ref_head_path)

        allowed_diff_keys = frozenset(
            k
            for hf_key in edited_tensors
            for k in map_hf_decoder_key_to_cpu_head_keys(str(hf_key), cfg, policy=cand_policy)
        )
        expected_keys = expected_cpu_head_keys_for_policy(cfg, cand_policy)
        with ref_head_path.open("rb") as sf, mmap.mmap(sf.fileno(), 0, access=mmap.ACCESS_READ) as stock_mm:
            stock_mv = memoryview(stock_mm)

            def _verify_unedited_slices(cand_mv: memoryview) -> None:
                for key in sorted(expected_keys):
                    s_info = stock_hdr[key]
                    c_info = cand_hdr[key]
                    if s_info["dtype"] != c_info["dtype"] or s_info["shape"] != c_info["shape"]:
                        raise ValueError(f"Derived cpu_head tensor {key!r} dtype/shape mismatch vs stock")
                    s_s, s_e = int(s_info["data_offsets"][0]), int(s_info["data_offsets"][1])
                    c_s, c_e = int(c_info["data_offsets"][0]), int(c_info["data_offsets"][1])
                    if (
                        key not in allowed_diff_keys
                        and stock_mv[stock_off + s_s : stock_off + s_e] != cand_mv[cand_off + c_s : cand_off + c_e]
                    ):
                        raise ValueError(
                            f"Derived cpu_head modified undeclared tensor {key!r} outside manifest {stage!r}"
                        )

            try:
                if owns_tmp_cand:
                    if not isinstance(cand_head, bytes):
                        raise TypeError("Expected bytes cand_head when owns_tmp_cand is True")
                    with memoryview(cand_head) as cand_mv:
                        _verify_unedited_slices(cand_mv)
                else:
                    with (
                        tmp_cand.open("rb") as cf,
                        mmap.mmap(cf.fileno(), 0, access=mmap.ACCESS_READ) as cand_mm,
                        memoryview(cand_mm) as cand_mv,
                    ):
                        _verify_unedited_slices(cand_mv)
            finally:
                stock_mv.release()

        deltas: dict[str, np.ndarray] = {}
        with (
            safe_open(str(tmp_cand), framework="numpy") as c_sf,
            safe_open(str(ref_head_path), framework="numpy") as s_sf,
        ):
            for hf_key, t_stat in edited_tensors.items():
                mapped = map_hf_decoder_key_to_cpu_head_keys(hf_key, cfg, policy=cand_policy)
                req_norm = (
                    float(t_stat.get("applied_delta_frob_norm", 0.0))
                    if isinstance(t_stat, Mapping)
                    else 0.0
                )
                if req_norm > 0.0:
                    if all(np.array_equal(c_sf.get_tensor(mk), s_sf.get_tensor(mk)) for mk in mapped):
                        raise ValueError(
                            f"Derived cpu_head carries stage {stage!r} metadata but tensor {hf_key!r} is unedited stock"
                        )
                if len(mapped) == 2 and mapped[0].endswith(".q") and mapped[1].endswith(".scale"):
                    base_name = mapped[0][:-2]
                    if base_name.endswith((".ffn.down", ".self.o", ".cross.o", ".cross.q")):
                        mq = c_sf.get_tensor(mapped[0]).astype(np.float32)
                        ms = c_sf.get_tensor(mapped[1]).astype(np.float32)
                        w_deq = mq * ms[:, None]
                        if base_name.endswith(".ffn.down"):
                            w_deq = w_deq / np.float32(cand_gauge)
                        w_stk = np.asarray(stock_weights[hf_key], dtype=np.float32)
                        if w_deq.shape == w_stk.shape:
                            deltas[hf_key] = w_deq - w_stk
                elif len(mapped) == 2 and mapped[0].endswith(".q4") and mapped[1].endswith(".s4"):
                    base_name = mapped[0][:-3]
                    if base_name.endswith((".ffn.down", ".self.o", ".cross.o", ".cross.q")):
                        w_deq = dequantize_matrix4_b64(c_sf.get_tensor(mapped[0]), c_sf.get_tensor(mapped[1]))
                        if base_name.endswith(".ffn.down"):
                            w_deq = w_deq / np.float32(cand_gauge)
                        w_stk = np.asarray(stock_weights[hf_key], dtype=np.float32)
                        if w_deq.shape == w_stk.shape:
                            deltas[hf_key] = w_deq - w_stk
                elif len(mapped) == 4 and mapped[0].endswith(".w1"):
                    base_name = mapped[0][:-3]
                    if base_name.endswith(".self.o"):
                        w_deq = dequantize_matrix1_b64(
                            c_sf.get_tensor(mapped[0]),
                            c_sf.get_tensor(mapped[1]),
                            c_sf.get_tensor(mapped[2]),
                            c_sf.get_tensor(mapped[3]),
                        )
                        w_stk = np.asarray(stock_weights[hf_key], dtype=np.float32)
                        if w_deq.shape == w_stk.shape:
                            deltas[hf_key] = w_deq - w_stk
        return deltas, cand_schema, c_meta
    finally:
        if owns_tmp_cand and tmp_cand.exists():
            tmp_cand.unlink()
        if tmp_ref_dir is not None and tmp_ref_dir.exists():
            shutil.rmtree(tmp_ref_dir, ignore_errors=True)


def reconcile_derived_cpu_head(
    model_dir: Path,
    out_dir: Path,
    *,
    stock_path: Path,
    stock_weights: Mapping[str, np.ndarray],
    cfg: CohereConfig,
    vocab_payload: Mapping[str, object],
    pre_existing_heads: Sequence[tuple[str, bytes | Path]],
    decoder_q4: bool = False,
    decoder_q4_policy: DecoderQ4Policy | str | None = None,
    ignore_manifest: bool = False,
    stock_sha256: str | None = None,
) -> tuple[dict[str, object], dict[str, np.ndarray]]:
    """Fail-closed authoritative reconciliation of cpu_head.safetensors against weight_edit_manifest.json."""
    policy = resolve_decoder_q4_policy(decoder_q4=decoder_q4, decoder_q4_policy=decoder_q4_policy)
    manifest_path = model_dir / "weight_edit_manifest.json"
    if ignore_manifest or not manifest_path.is_file():
        return {"reconciled": False, "source": "stock"}, {}

    raw_man = json.loads(manifest_path.read_text(encoding="utf-8"))
    if not isinstance(raw_man, dict):
        raise ValueError(f"{manifest_path}: expected JSON object")
    if stock_sha256 is not None:
        if not is_valid_sha256_hex(stock_sha256):
            raise ValueError(f"Invalid precomputed stock_sha256: {stock_sha256!r}")
        stock_sha = stock_sha256
    else:
        stock_sha = sha256_file(stock_path)
    man_src_sha = str(raw_man.get("source_sha256", "")).strip()
    if man_src_sha != stock_sha:
        raise ValueError(
            f"{manifest_path}: source_sha256 {man_src_sha!r} != stock checkpoint sha256 {stock_sha!r}"
        )
    stage = str(raw_man.get("stage", "")).strip()
    if not stage:
        raise ValueError(f"{manifest_path}: missing non-empty stage name")
    tensors = raw_man.get("tensors")
    if not isinstance(tensors, Mapping):
        raise ValueError(f"{manifest_path}: missing 'tensors' mapping")
    if not tensors:
        return {"reconciled": False, "source": "manifest_empty", "stage": stage}, {}

    for hf_key in tensors:
        map_hf_decoder_key_to_cpu_head_keys(str(hf_key), cfg, policy=policy)

    raw_skipped = vocab_payload.get("skipped_encoder_layers")
    skipped_layers: list[int] | None = (
        [int(i) for i in raw_skipped]
        if isinstance(raw_skipped, Sequence) and not isinstance(raw_skipped, (str, bytes)) and raw_skipped
        else None
    )

    ckpt_candidates: list[Path] = [model_dir / "model.safetensors"]
    out_ckpt_raw = raw_man.get("output_checkpoint")
    if isinstance(out_ckpt_raw, str) and out_ckpt_raw.strip():
        ckpt_candidates.append(Path(out_ckpt_raw))
    expected_out_sha = str(raw_man.get("output_sha256", "")).strip()
    for cand_ckpt in ckpt_candidates:
        if not cand_ckpt.is_file():
            continue
        c_hdr, _ = read_safetensors_header(cand_ckpt)
        raw_m = c_hdr.get("__metadata__")
        c_meta = {str(k): str(v) for k, v in raw_m.items()} if isinstance(raw_m, dict) else {}
        if (
            c_meta.get(DERIVED_META_KEY) == "1"
            and c_meta.get(SOURCE_SHA_META_KEY) == stock_sha
            and c_meta.get(STAGE_META_KEY) == stage
        ):
            if expected_out_sha and sha256_file(cand_ckpt) != expected_out_sha:
                raise ValueError(f"{cand_ckpt}: sha256 disagrees with {manifest_path} output_sha256")
            derived_w, derived_m = open_lazy_safetensors_f32(cand_ckpt)
            try:
                export_cpu_head_and_vocab(
                    model_dir,
                    derived_w,
                    cfg,
                    out_dir,
                    source_meta=derived_m,
                    decoder_q4_policy=policy,
                    skipped_encoder_layers=skipped_layers,
                )
                deltas = {
                    str(k): np.asarray(derived_w[str(k)], dtype=np.float32)
                    - np.asarray(stock_weights[str(k)], dtype=np.float32)
                    for k in tensors
                }
            finally:
                derived_w.close()
            return {
                "reconciled": True,
                "source": str(cand_ckpt),
                "stage": stage,
                "edited_keys": sorted(str(k) for k in tensors),
            }, deltas

    deltas_ckpt_raw = raw_man.get("deltas_checkpoint")
    expected_deltas_sha = str(raw_man.get("deltas_sha256", "")).strip()
    if isinstance(deltas_ckpt_raw, str) and deltas_ckpt_raw.strip():
        d_cand = Path(deltas_ckpt_raw.strip())
        if not d_cand.is_absolute():
            d_cand = model_dir / d_cand
        if not d_cand.is_file():
            raise ValueError(f"{manifest_path}: declared deltas_checkpoint {d_cand} does not exist")
        d_hdr, _ = read_safetensors_header(d_cand)
        d_raw_m = d_hdr.get("__metadata__")
        d_meta = {str(k): str(v) for k, v in d_raw_m.items()} if isinstance(d_raw_m, dict) else {}
        if (
            d_meta.get(DERIVED_META_KEY) != "1"
            or d_meta.get(SOURCE_SHA_META_KEY) != stock_sha
            or d_meta.get(STAGE_META_KEY) != stage
        ):
            raise ValueError(f"{d_cand}: provenance metadata mismatch vs {manifest_path}: {d_meta}")
        if expected_deltas_sha and sha256_file(d_cand) != expected_deltas_sha:
            raise ValueError(f"{d_cand}: sha256 disagrees with {manifest_path} deltas_sha256")
        expected_edit_keys = frozenset(str(k) for k in tensors)
        actual_edit_keys = frozenset(str(k) for k in d_hdr if k != "__metadata__")
        if actual_edit_keys != expected_edit_keys:
            raise ValueError(
                f"{d_cand}: tensor keys {sorted(actual_edit_keys)} != manifest keys {sorted(expected_edit_keys)}"
            )
        sidecar_w, sidecar_m = open_lazy_safetensors_f32(d_cand)
        try:
            overrides_sc: dict[str, np.ndarray] = {}
            deltas_sc: dict[str, np.ndarray] = {}
            for k in sorted(expected_edit_keys):
                w_ed = np.asarray(sidecar_w[k], dtype=np.float32)
                w_st = np.asarray(stock_weights[k], dtype=np.float32)
                if w_ed.shape != w_st.shape:
                    raise ValueError(f"{d_cand}: shape mismatch for {k!r}: {w_ed.shape} != {w_st.shape}")
                overrides_sc[k] = w_ed
                deltas_sc[k] = w_ed - w_st
            export_cpu_head_and_vocab(
                model_dir,
                OverlayWeights(stock_weights, overrides_sc),
                cfg,
                out_dir,
                source_meta=sidecar_m,
                decoder_q4_policy=policy,
                skipped_encoder_layers=skipped_layers,
            )
        finally:
            sidecar_w.close()
        return {
            "reconciled": True,
            "source": str(d_cand),
            "stage": stage,
            "edited_keys": sorted(expected_edit_keys),
        }, deltas_sc

    target_schema, _ = cpu_head_schema_for_policy(policy)
    stock_head_path = out_dir / "cpu_head.safetensors"
    verified_payload: bytes | Path | None = None
    verified_label: str | None = None
    verified_schema: str | None = None
    verified_meta: dict[str, str] = {}
    verified_deltas: dict[str, np.ndarray] = {}
    errors: list[str] = []
    for label, head_src in pre_existing_heads:
        try:
            deltas, cand_schema, cand_meta = verify_and_extract_derived_head_deltas(
                stock_head_path,
                head_src,
                model_dir=model_dir,
                cfg=cfg,
                vocab_payload=vocab_payload,
                stock_weights=stock_weights,
                stock_sha256=stock_sha,
                stage=stage,
                edited_tensors=tensors,
            )
        except ValueError as exc:
            errors.append(f"{label}: {exc}")
            continue
        if verified_payload is None:
            verified_payload = head_src
            verified_label = label
            verified_schema = cand_schema
            verified_meta = cand_meta
            verified_deltas = deltas

    if verified_payload is not None and verified_label is not None:
        verified_gauge = float(verified_meta.get("decoder_swiglu_gauge", "1.0"))
        if verified_schema == target_schema and verified_gauge == float(DECODER_SWIGLU_GAUGE):
            tmp_out = out_dir / ".cpu_head.reconciled.tmp"
            if isinstance(verified_payload, Path):
                shutil.copyfile(verified_payload, tmp_out)
            else:
                tmp_out.write_bytes(verified_payload)
            os.chmod(tmp_out, 0o644)
            os.replace(tmp_out, stock_head_path)
        else:
            missing_deltas = sorted(str(k) for k in tensors if str(k) not in verified_deltas)
            if missing_deltas:
                raise ValueError(
                    f"Cannot re-quantize derived {verified_schema} -> {target_schema}: "
                    f"missing extracted deltas for {missing_deltas}"
                )
            overrides = {
                k: np.asarray(stock_weights[k], dtype=np.float32) + delta for k, delta in verified_deltas.items()
            }
            prov_meta = {
                k: verified_meta[k]
                for k in (DERIVED_META_KEY, SOURCE_SHA_META_KEY, STAGE_META_KEY)
                if k in verified_meta
            }
            export_cpu_head_and_vocab(
                model_dir,
                OverlayWeights(stock_weights, overrides),
                cfg,
                out_dir,
                source_meta=prov_meta,
                decoder_q4_policy=policy,
                skipped_encoder_layers=skipped_layers,
            )
        return {
            "reconciled": True,
            "source": verified_label,
            "source_schema": verified_schema,
            "target_schema": target_schema,
            "stage": stage,
            "edited_keys": sorted(str(k) for k in tensors),
        }, verified_deltas

    detail = f" ({'; '.join(errors)})" if errors else ""
    raise ValueError(
        f"{manifest_path} declares active decoder edit stage {stage!r}, but no matching derived "
        f"model.safetensors or verified cpu_head.safetensors was found in {model_dir}{detail}"
    )

