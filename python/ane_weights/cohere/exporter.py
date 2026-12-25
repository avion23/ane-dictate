"""CoreML ANE exporter implementation for `CohereLabs/cohere-transcribe-2.0` (`2.0B`).

For `2.0B` (48 layers, d=1280), `plan_runtime_ane_stages` splits the encoder into `6 × 8L` zero-copy stages
(`encoder_s0` .. `encoder_s5`) for `T=32` and `T=112` buckets.

General body matrices (`L1..L_{N-3}`) are W4 group-32 LUT palettized, while boundary layers (`L0, L_{N-2}, L_{N-1}`)
are Q8 per-channel quantized and `RMSNorm` scales, BN-folded depthwise convs, and heads remain in FP16/FP32.
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import shutil
import subprocess
import tempfile
import time
from collections.abc import Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from pathlib import Path

import numpy as np

from ane_weights.cohere.calibration import (  # noqa: F401
    augment_gptq_calibration_clips,
    augment_gptq_calibration_clips_weighted,
    cohere_mel_spectrogram,
    cohere_subsampling_forward,
    extract_cohere_calibration_chunks,
    extract_cohere_calibration_hidden_states,
    fit_cohere_encoder_jlens_sensitivity,
)
from ane_weights.cohere.compute_plan import (  # noqa: F401
    inspect_compute_plan,
    inspect_compute_plans_batch,
)
from ane_weights.cohere.cpu_head_export import (  # noqa: F401
    OverlayWeights,
    export_cpu_head_and_vocab,
    map_hf_decoder_key_to_cpu_head_keys,
    reconcile_derived_cpu_head,
    verify_and_extract_derived_head_deltas,
)
from ane_weights.cohere.encoder_gptq import (  # noqa: F401
    apply_gptaq_teacher_shift,
    inv_residual_frame_weights,
    normalize_bounded_row_weights,
    run_sequential_cohere_gptq_w4,
)
from ane_weights.cohere.hf_bundle import (
    verify_cohere_bundle_manifest,
    write_cohere_bundle_manifest,
)
from ane_weights.cohere.mil_encoder import (  # noqa: F401
    audit_compressed_encoder_mil,
    build_stage_mil_program,
    compress_cohere_encoder,
    extract_compressed_q4_luts,
    make_replay_q4_lut_fn,
    reset_stale_palettize_pool,
)
from ane_weights.cohere.model import conv2d_3x3_s2_pad1, fold_depthwise_bn  # noqa: F401
from ane_weights.cohere.quant_pack import (  # noqa: F401
    GptqMomentMode,
    PackedQ4Weights,
    PackedW4LinearWeights,
    StreamingHessian,
    checked_f16,
    cohere_ane_rmsnorm,
    cohere_conv_dw_silu_gauged,
    cohere_q8_sym_codes,
    compute_w4_row_scales,
    dequantize_matrix4_b64,
    exact_q4_lut_fn,
    expected_encoder_linear_ops,
    is_pre_palettized_q4,
    pack_q4_lut_tensor,
    profile_cohere_pw2_fp8_scales,
    psd_gram_factor,
    quantize_matrix4_b64,
    quantize_matrix8_i8,
    rope_cos_sin_tables,
    sigmoid_np,
    silu_np,
    simulate_q8_per_channel,
)
from ane_weights.cohere.spec import (
    COHERE_ENCODER_MIL_LINEAR_SUFFIXES,
    COHERE_ENCODER_W2_SAFE_SUFFIXES,
    COHERE_FP16_ANE_MAC_THRESHOLD,
    COHERE_Q8_MAX_SAFE_FP8_SCALE,
    COHERE_W4_REL_ACT_ERR_THRESHOLD,
    PW2_DOWN_GAUGE,
    SWIGLU_DOWN_GAUGE,
    CohereConfig,
    DecoderQ4Policy,
    PrecisionTier,
    RemappedWeights,
    ane_rmsnorm_exponent_gauge,
    augment_per_tensor_q8_protection_plan,
    build_encoder_q4_protection_plan,
    classify_tensor_role,
    cohere_ane_residual_scale,
    cpu_head_schema_for_policy,
    estimate_bundle_footprint_bytes,
    plan_runtime_ane_stages,
    qk_subnormal_lift_scale,
    remap_fp8_scales,
    resolve_decoder_q4_policy,
    resolve_encoder_op_fp8_scales,
    validate_bundle_jetsam_budget,
    validate_encoder_op_precision_tiers,
)
from ane_weights.safetensors_io import (
    DERIVED_META_KEY,
    LazySafetensorsF32,  # noqa: F401
    load_fp8_scales_safetensors,
    load_raw_safetensors_f32,  # noqa: F401
    open_lazy_safetensors_f32,
    resolve_stock_safetensors_path,
)
from ane_weights.weight_guard_cli import run_canonical_weight_guard_gate

BUCKETS: tuple[int, ...] = (32, 64, 112)


def plan_cohere_ane_stages(cfg: CohereConfig) -> list[dict[str, object]]:
    """Plans the CoreML `.mlmodelc` stage boundaries and tap outputs for `cfg`."""
    split = cfg.ane_stage_split_layer
    stages: list[dict[str, object]] = [
        {
            "name": "encoder_s0",
            "layer_start": 0,
            "layer_end": split,
            "outputs": ("h_ctc", "h_wb") if split < cfg.enc_layers else ("h_ctc", "h_wb", "enc_final"),
            "ctc_tap_layer": cfg.ctc_layer,
            "wb_tap_layer": cfg.wb_layer,
        }
    ]
    if split < cfg.enc_layers:
        stages.append(
            {
                "name": "encoder_s1",
                "layer_start": split,
                "layer_end": cfg.enc_layers,
                "outputs": ("enc_final",),
            }
        )
    return stages


def _stage_op_sets(
    q4_plan_use: Mapping[str, tuple[PrecisionTier, str]],
    override_linear_ops: Mapping[str, np.ndarray] | None,
    l_lo: int,
    l_hi: int,
) -> tuple[set[str], set[str], set[str], set[str], set[str], set[str] | None]:
    stage_fp16_ops = {
        op
        for op, (tier, _) in q4_plan_use.items()
        if tier is PrecisionTier.FP16 and l_lo <= int(op.split("_", 1)[0][1:]) < l_hi
    }
    stage_q8_ops = {
        op
        for op, (tier, _) in q4_plan_use.items()
        if tier is PrecisionTier.Q8_CHANNEL and l_lo <= int(op.split("_", 1)[0][1:]) < l_hi
    }
    stage_w3_ops = {
        op
        for op, (tier, _) in q4_plan_use.items()
        if tier is PrecisionTier.W3_LUT and l_lo <= int(op.split("_", 1)[0][1:]) < l_hi
    }
    stage_w2_ops = {
        op
        for op, (tier, _) in q4_plan_use.items()
        if tier is PrecisionTier.W2_LUT and l_lo <= int(op.split("_", 1)[0][1:]) < l_hi
    }
    stage_w1_ops = {
        op
        for op, (tier, _) in q4_plan_use.items()
        if tier is PrecisionTier.W1_LUT and l_lo <= int(op.split("_", 1)[0][1:]) < l_hi
    }
    stage_pre_pal_ops = (
        {op for op in override_linear_ops if l_lo <= int(op.split("_", 1)[0][1:]) < l_hi}
        if override_linear_ops is not None
        else None
    )
    return stage_fp16_ops, stage_q8_ops, stage_w3_ops, stage_w2_ops, stage_w1_ops, stage_pre_pal_ops


def _initial_cached_q4_luts(
    precision: str,
    stage_pre_pal_ops: set[str] | None,
    override_linear_ops: Mapping[str, np.ndarray] | None,
) -> dict[str, tuple[np.ndarray, np.ndarray]] | None:
    if precision == "q4" and stage_pre_pal_ops and isinstance(override_linear_ops, PackedQ4Weights):
        return {op: override_linear_ops.unpack_lut_and_indices(op) for op in stage_pre_pal_ops}
    return None


def _initial_cached_w4_linear(
    precision: str,
    w4_linear_int4: bool,
    override_linear_ops: Mapping[str, np.ndarray] | None,
    l_lo: int,
    l_hi: int,
) -> dict[str, tuple[np.ndarray, np.ndarray]] | None:
    if precision == "q4" and w4_linear_int4 and isinstance(override_linear_ops, PackedW4LinearWeights):
        return {
            op: override_linear_ops.unpack_int4_and_scales(op)
            for op in override_linear_ops
            if l_lo <= int(op.split("_", 1)[0][1:]) < l_hi
        }
    return None


def _compile_mlpackages(pkg_paths: Sequence[Path], out_dir: Path) -> list[float]:
    def _compile_one(pkg_p: Path) -> float:
        tc = time.time()
        subprocess.run(
            ["xcrun", "coremlcompiler", "compile", str(pkg_p), str(out_dir)],
            check=True,
            capture_output=True,
            text=True,
        )
        return time.time() - tc

    max_workers = max(1, min(len(pkg_paths), min((os.cpu_count() or 2) // 2, 3)))
    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        return list(pool.map(_compile_one, pkg_paths))


def _resolve_stage_w4_row_scales(
    weights: Mapping[str, np.ndarray],
    cfg: CohereConfig,
    *,
    l_lo: int,
    l_hi: int,
    stage_fp16_ops: set[str],
    stage_q8_ops: set[str],
    override_linear_ops: Mapping[str, np.ndarray] | None,
    override_biases: Mapping[str, np.ndarray] | None,
    w4_per_tensor_row_scale: bool,
) -> dict[str, np.ndarray] | None:
    if not w4_per_tensor_row_scale:
        return None
    if isinstance(override_linear_ops, PackedQ4Weights):
        scales: dict[str, np.ndarray] = {}
        for l_idx in range(l_lo, l_hi):
            for suffix in COHERE_ENCODER_MIL_LINEAR_SUFFIXES:
                op_name = f"l{l_idx}_{suffix}"
                if op_name in stage_fp16_ops or op_name in stage_q8_ops:
                    continue
                rs = override_linear_ops.row_scale(op_name)
                if rs is None:
                    raise RuntimeError(f"{op_name}: missing PackedQ4Weights row_scale under w4_per_tensor_row_scale")
                scales[op_name] = rs
        return scales
    res_scale, _ = ane_rmsnorm_exponent_gauge(cfg.rms_norm_eps, cohere_ane_residual_scale(cfg))
    ff_res_scale = float(cfg.ffn_residual_scale) * float(res_scale)
    ff_down_scale = ff_res_scale * float(SWIGLU_DOWN_GAUGE)
    pw2_scale = float(res_scale) * float(PW2_DOWN_GAUGE)
    out: dict[str, np.ndarray] = {}
    for l_idx in range(l_lo, l_hi):
        p = f"encoder.layers.{l_idx}."
        for suffix in COHERE_ENCODER_MIL_LINEAR_SUFFIXES:
            op_name = f"l{l_idx}_{suffix}"
            if op_name in stage_fp16_ops or op_name in stage_q8_ops:
                continue
            b_arr: np.ndarray | None
            if suffix == "ff1_gu":
                w_arr = np.concatenate(
                    [weights[p + "feed_forward1.gate_proj.weight"], weights[p + "feed_forward1.up_proj.weight"]],
                    axis=0,
                )
                b_arr = np.concatenate(
                    [weights[p + "feed_forward1.gate_proj.bias"], weights[p + "feed_forward1.up_proj.bias"]], axis=0
                )
            elif suffix == "ff2_gu":
                w_arr = np.concatenate(
                    [weights[p + "feed_forward2.gate_proj.weight"], weights[p + "feed_forward2.up_proj.weight"]],
                    axis=0,
                )
                b_arr = np.concatenate(
                    [weights[p + "feed_forward2.gate_proj.bias"], weights[p + "feed_forward2.up_proj.bias"]], axis=0
                )
            elif suffix == "ff1_down":
                w_arr = weights[p + "feed_forward1.down_proj.weight"] * ff_down_scale
                b_arr = weights[p + "feed_forward1.down_proj.bias"] * ff_res_scale
            elif suffix == "ff2_down":
                w_arr = weights[p + "feed_forward2.down_proj.weight"] * ff_down_scale
                b_arr = weights[p + "feed_forward2.down_proj.bias"] * ff_res_scale
            elif suffix == "qkv":
                wq = weights[p + "self_attn.linear_q.weight"]
                wk = weights[p + "self_attn.linear_k.weight"]
                lift = qk_subnormal_lift_scale(wq, wk)
                w_arr = np.concatenate([wq * lift, wk * lift, weights[p + "self_attn.linear_v.weight"]], axis=0)
                b_arr = None
            elif suffix == "att_out":
                w_arr = weights[p + "self_attn.linear_out.weight"] * float(res_scale)
                b_arr = weights[p + "self_attn.linear_out.bias"] * float(res_scale)
            elif suffix == "pw1":
                w_arr = weights[p + "conv.pointwise_conv1.weight"].reshape(2 * cfg.enc_hidden, cfg.enc_hidden)
                b_arr = weights[p + "conv.pointwise_conv1.bias"]
            elif suffix == "pw2":
                w_arr = weights[p + "conv.pointwise_conv2.weight"].reshape(cfg.enc_hidden, cfg.enc_hidden) * pw2_scale
                b_arr = weights[p + "conv.pointwise_conv2.bias"] * float(res_scale)
            else:
                raise ValueError(f"Unexpected suffix {suffix!r}")
            if override_biases is not None and op_name in override_biases:
                b_arr = override_biases[op_name]
            out[op_name] = compute_w4_row_scales(w_arr, bias=b_arr, name=op_name)
    return out


def _build_and_compress_stage(
    weights: Mapping[str, np.ndarray],
    cfg: CohereConfig,
    precision: str,
    *,
    l_lo: int,
    l_hi: int,
    t_cap: int,
    is_last: bool,
    override_linear_ops: Mapping[str, np.ndarray] | None,
    override_biases: Mapping[str, np.ndarray] | None,
    stage_fp16_ops: set[str],
    stage_q8_ops: set[str],
    stage_pre_pal_ops: set[str] | None,
    cached_q4_luts: Mapping[str, tuple[np.ndarray, np.ndarray]] | None,
    stage_w4_row_scales: Mapping[str, np.ndarray] | None = None,
    stage_w3_ops: set[str] | None = None,
    stage_w2_ops: set[str] | None = None,
    w2_group_size: int = 32,
    stage_w1_ops: set[str] | None = None,
    w1_group_size: int = 1,
    static_rmsnorm: bool = False,
    w4_linear_int4: bool = False,
    cached_w4_linear: Mapping[str, tuple[np.ndarray, np.ndarray]] | None = None,
    fuse_qk_norm_rope: bool = False,
    rope_rot_half: bool = False,
):
    fp16_model = build_stage_mil_program(
        weights,
        cfg,
        layer_start=l_lo,
        layer_end=l_hi,
        t_frames=t_cap,
        include_final_norm=is_last,
        include_attn_mask=True,
        single_output=True,
        override_linear_ops=None if w4_linear_int4 else override_linear_ops,
        override_biases=override_biases,
        w4_row_scales=stage_w4_row_scales,
        static_rmsnorm=static_rmsnorm,
        fuse_qk_norm_rope=fuse_qk_norm_rope,
        rope_rot_half=rope_rot_half,
    )
    compressed = compress_cohere_encoder(
        fp16_model,
        cfg,
        precision,
        layer_start=l_lo,
        layer_end=l_hi,
        q8_protected_ops=stage_q8_ops,
        fp16_protected_ops=stage_fp16_ops,
        w3_ops=stage_w3_ops,
        w2_ops=stage_w2_ops,
        w2_group_size=w2_group_size,
        w1_ops=stage_w1_ops,
        w1_group_size=w1_group_size,
        pre_palettized_ops=None if w4_linear_int4 else stage_pre_pal_ops,
        cached_q4_luts=None if w4_linear_int4 else cached_q4_luts,
        w4_row_scales=stage_w4_row_scales,
        w4_linear_int4=w4_linear_int4,
        cached_w4_linear=cached_w4_linear,
    )
    del fp16_model
    return compressed


def _record_stage_plan_stats(
    report: dict[str, object],
    stage_bytes_by_bucket: dict[int, list[int]],
    plan_stats: dict[str, object],
    *,
    key: str,
    label: str,
    l_lo: int,
    l_hi: int,
    t_cap: int,
    t0: float,
    compile_s: float,
    size_b: int,
    multifunction: bool,
) -> None:
    if not plan_stats["ane_ops"] or plan_stats["ane_ops"] != plan_stats["total_ops"]:
        extra = "" if multifunction else f", non_ane={plan_stats['non_ane_ops'][:5]}"
        raise RuntimeError(
            f"ANE offload gate FAILED on {label}: cpu_ops={plan_stats['cpu_ops']}, "
            f"gpu_ops={plan_stats['gpu_ops']}{extra}"
        )
    stage_bytes_by_bucket[t_cap].append(size_b)
    plan_stats["layer_start"] = l_lo
    plan_stats["layer_end"] = l_hi
    plan_stats["compile_s"] = round(compile_s, 3)
    plan_stats["export_s"] = round(time.time() - t0, 3)
    plan_stats["size_bytes"] = size_b
    if multifunction:
        plan_stats["multifunction"] = True
    report["buckets"][key] = plan_stats


def export_cohere_bundle(
    model_dir: Path,
    out_dir: Path,
    *,
    precision: str = "q4",
    buckets: tuple[int, ...] = (32, 112),
    max_layers_per_stage: int = 24,
    gptq_w4: bool = False,
    calib_dir: Path | None = None,
    calib_clips: Sequence[Path] | None = None,
    gptq_damp_rel: float = 1e-2,
    gptq_block_cols: int = 64,
    gptq_max_frames_per_clip: int = 112,
    gptq_actorder: bool = True,
    gptq_moment_mode: GptqMomentMode = GptqMomentMode.UNCENTERED,
    gptq_bias_correction: bool = False,
    gptq_compute_rtn_baseline: bool = True,
    gptq_multi_condition: bool = True,
    gptq_calib_seed: int = 20261215,
    gptq_oas_shrink: bool = True,
    gptq_jlens: bool = True,
    gptq_split_qkv_fisher: bool = True,
    gptq_wk_obc: bool = False,
    gptq_wk_use_col_weights: bool = False,
    gptq_gptaq_alpha: float = 0.15,
    gptq_smooth_alpha: float = 0.0,
    decoder_q4: bool = False,
    decoder_q4_policy: DecoderQ4Policy | str | None = None,
    w4_per_tensor_row_scale: bool = False,
    static_rmsnorm: bool = False,
    w4_linear_int4: bool = False,
    w4_linear_clip_only: bool = False,
    fuse_qk_norm_rope: bool = False,
    rope_rot_half: bool = False,
    multifunction: bool = False,
    ignore_weight_edit_manifest: bool = False,
    allow_missing_fp8_scales: bool = False,
    q4_plan: Mapping[str, tuple[PrecisionTier, str]] | None = None,
    w3_ops: set[str] | None = None,
    w2_ops: set[str] | None = None,
    w2_policy: str = "none",
    w2_group_size: int = 32,
    w1_ops: set[str] | None = None,
    w1_policy: str = "none",
    w1_group_size: int = 1,
    weight_overrides: Mapping[str, np.ndarray] | None = None,
    prepacked_linear_ops: PackedQ4Weights | None = None,
    prepacked_biases: Mapping[str, np.ndarray] | None = None,
    skip_enc_layers: Sequence[int] | None = None,
    stock_sha256: str | None = None,
    verify_manifest_sha256: bool = True,
    emit_weight_receipt: bool = True,
    run_weight_guard: bool = True,
) -> dict[str, object]:
    """Exports a complete Cohere Transcribe 2.0 (2.0B 48L) CoreML ANE bundle + CPU Matrix8 head."""
    buckets = tuple(int(b) for b in buckets)
    if not buckets or any(b <= 0 for b in buckets):
        raise ValueError(f"buckets must contain positive integers, got {buckets!r}")
    if len(buckets) != len(set(buckets)):
        raise ValueError(f"Duplicate bucket capacities are not allowed: {buckets!r}")
    if multifunction and len(buckets) < 2:
        raise ValueError(f"multifunction=True requires at least 2 distinct buckets, got {buckets!r}")
    if w4_per_tensor_row_scale and precision != "q4":
        raise ValueError(f"--w4-per-tensor-row-scale requires precision='q4', got {precision!r}")
    if w4_linear_int4 and (precision != "q4" or w4_per_tensor_row_scale):
        raise ValueError("w4_linear_int4 requires precision='q4' without w4_per_tensor_row_scale")
    if w4_linear_clip_only and (not w4_linear_int4 or gptq_w4):
        raise ValueError("w4_linear_clip_only requires w4_linear_int4=True and gptq_w4=False")

    clean_calib_audio: list[np.ndarray] | None = None
    loaded_calib_audio: list[np.ndarray] | None = None
    calib_clip_weights: list[float] | None = None
    calib_leakage_audit: dict[str, object] | None = None
    raw_calib_count = 0
    if gptq_w4:
        if precision != "q4":
            raise ValueError(f"--gptq-w4 requires precision='q4', got {precision!r}")
        if calib_dir is None and not calib_clips:
            raise FileNotFoundError("Calibration corpus required for --gptq-w4 (pass --calib-dir or --calib-clips)")
        if calib_dir is not None or calib_clips:
            from ane_weights.corpus_audit import audit_calibration_against_eval
            from ane_weights.interp.checkpoint import sanitize_portable_paths

            cache_root = Path.home() / ".cache" / "ane-dictate"
            candidate_eval_dirs = (
                cache_root / "eval_quality_v1",
                cache_root / "corpora" / "locked_human_mde050_v1",
            )
            eval_dirs_to_check = tuple(p for p in candidate_eval_dirs if p.is_dir())
            audit_target: Path | Sequence[Path] = (
                calib_dir if calib_dir is not None else tuple(Path(p) for p in calib_clips or ())
            )
            calib_leakage_audit = sanitize_portable_paths(
                audit_calibration_against_eval(
                    audit_target,
                    eval_dirs=eval_dirs_to_check,
                    check_builtin_eval=True,
                )
            )
            if not calib_leakage_audit["passed"]:
                raise ValueError(
                    "Calibration corpus failed leakage audit against eval sets: "
                    f"wav_overlaps={len(calib_leakage_audit['wav_sha256_overlaps'])}, "
                    f"transcript_overlaps={len(calib_leakage_audit['transcript_overlaps'])}"
                )
        from ane_weights.gptq import load_calibration_clips

        clean_calib_audio = load_calibration_clips(
            calib_dir=calib_dir,
            calib_clips=calib_clips,
            allow_tts_synthesis=False,
        )
        raw_calib_count = len(clean_calib_audio)
        if gptq_multi_condition:
            loaded_calib_audio, calib_clip_weights = augment_gptq_calibration_clips_weighted(
                clean_calib_audio,
                seed=gptq_calib_seed,
                clean_weight=1.0,
                augmented_weight=0.20,
            )
        else:
            loaded_calib_audio = list(clean_calib_audio)
            calib_clip_weights = [1.0] * len(clean_calib_audio)

    st_path = resolve_stock_safetensors_path(model_dir)
    cfg_raw = json.loads((model_dir / "config.json").read_text(encoding="utf-8"))
    raw_weights, meta = open_lazy_safetensors_f32(st_path)
    weights: Mapping[str, np.ndarray] = (
        OverlayWeights(raw_weights, weight_overrides) if weight_overrides else raw_weights
    )
    try:
        fp8_file = model_dir / "fp8_scales.safetensors"
        if not fp8_file.is_file() and not allow_missing_fp8_scales:
            raise FileNotFoundError(
                f"fp8_scales.safetensors not found in {model_dir} "
                "(required to enforce the ANE Q8 fp8 < 150 MAC law; pass allow_missing_fp8_scales=True / "
                "--allow-missing-fp8-scales to opt out)"
            )
        fp8_scales = load_fp8_scales_safetensors(fp8_file) if fp8_file.is_file() else {}
        cfg_full = CohereConfig.from_hf_dict(cfg_raw, metadata=meta)
        skip_set = sorted({int(i) for i in (skip_enc_layers or ())})
        if skip_set:
            if any(i <= 0 or i >= cfg_full.enc_layers - 2 for i in skip_set):
                raise ValueError(f"Refusing to skip boundary encoder layers: {skip_set}")
            kept_layers = [li for li in range(cfg_full.enc_layers) if li not in set(skip_set)]
            from dataclasses import replace as _dc_replace

            cfg = _dc_replace(cfg_full, enc_layers=len(kept_layers))
            weights_view: Mapping[str, np.ndarray] = RemappedWeights(weights, kept_layers)
            if fp8_scales:
                fp8_scales = remap_fp8_scales(fp8_scales, kept_layers)
        else:
            cfg = cfg_full
            weights_view = weights
        stage_ranges = plan_runtime_ane_stages(cfg, max_layers_per_stage=max_layers_per_stage)

        pre_existing_heads: list[tuple[str, bytes | Path]] = []
        if (
            DERIVED_META_KEY not in meta
            and not ignore_weight_edit_manifest
            and (model_dir / "weight_edit_manifest.json").is_file()
        ):
            target_head_resolved = (out_dir / "cpu_head.safetensors").resolve()
            for sub_b in ("coreml_q8", "coreml_q4"):
                cand_h = model_dir / sub_b / "cpu_head.safetensors"
                if cand_h.is_file():
                    head_src: bytes | Path = (
                        cand_h.read_bytes() if cand_h.resolve() == target_head_resolved else cand_h
                    )
                    pre_existing_heads.append((f"{sub_b}/cpu_head.safetensors", head_src))

        policy = resolve_decoder_q4_policy(decoder_q4=decoder_q4, decoder_q4_policy=decoder_q4_policy)
        out_dir.mkdir(parents=True, exist_ok=True)
        vocab_payload, vitality = export_cpu_head_and_vocab(
            model_dir,
            weights_view,
            cfg,
            out_dir,
            source_meta=meta,
            decoder_q4_policy=policy,
            skipped_encoder_layers=skip_set or None,
        )
        reconcile_report: dict[str, object] = {
            "reconciled": False,
            "source": "derived_checkpoint" if DERIVED_META_KEY in meta else "stock",
        }
        reconciled_deltas: dict[str, np.ndarray] = {}
        if DERIVED_META_KEY not in meta:
            reconcile_report, reconciled_deltas = reconcile_derived_cpu_head(
                model_dir,
                out_dir,
                stock_path=st_path,
                stock_weights=weights_view,
                cfg=cfg,
                vocab_payload=vocab_payload,
                pre_existing_heads=pre_existing_heads,
                decoder_q4_policy=policy,
                ignore_manifest=ignore_weight_edit_manifest,
                stock_sha256=stock_sha256,
            )
            if reconcile_report.get("reconciled"):
                print(
                    f"[cohere_coreml] Reconciled derived cpu_head.safetensors from {reconcile_report['source']} "
                    f"(stage={reconcile_report['stage']})",
                    flush=True,
                )
        del pre_existing_heads
        cpu_head_bytes = (out_dir / "cpu_head.safetensors").stat().st_size

        if q4_plan is None:
            if precision == "q4" and w4_linear_int4:
                # Per-channel int4 avoids the Q8 x127 MAC amplification and measured smaller/better than
                # adding Q8 boundary/kurtosis ops; keep only fp8 >= 1000 massive-activation ops in FP16.
                resolved_plan_fp8 = resolve_encoder_op_fp8_scales(
                    cfg,
                    fp8_scales,
                    layer_start=0,
                    layer_end=cfg.enc_layers,
                    require_complete=bool(fp8_scales),
                    include_unprofiled=bool(fp8_scales),
                )
                q4_plan_use = {
                    op: (PrecisionTier.FP16, f"fp8={val:.0f}")
                    for op, val in sorted(resolved_plan_fp8.items())
                    if val is not None and val >= COHERE_FP16_ANE_MAC_THRESHOLD
                }
            else:
                q4_plan_use = build_encoder_q4_protection_plan(
                    cfg,
                    weights_view,
                    fp8_scales,
                    precision=precision,
                    layer_start=0,
                    layer_end=cfg.enc_layers,
                    require_complete_fp8=bool(fp8_scales),
                )
                if precision == "q4" and w4_per_tensor_row_scale:
                    q4_plan_use = augment_per_tensor_q8_protection_plan(
                        cfg, weights_view, fp8_scales, q4_plan_use
                    )
        else:
            valid_ops = expected_encoder_linear_ops(cfg)
            unknown_plan_ops = sorted(set(q4_plan) - valid_ops)
            if unknown_plan_ops:
                raise ValueError(f"Precomputed q4_plan contains unknown op(s): {unknown_plan_ops[:5]}")
            q4_plan_use = dict(q4_plan)
        if w1_policy not in ("none", "keep_down_qkv_w4", "all_body"):
            raise ValueError(f"Unsupported w1_policy {w1_policy!r}")
        if w1_group_size not in (1, 2, 4, 8, 16, 32):
            raise ValueError(f"w1_group_size must be in (1, 2, 4, 8, 16, 32), got {w1_group_size}")
        w1_op_set = set(w1_ops or ())
        if w1_policy != "none":
            for l_idx in range(cfg.enc_layers):
                for suf in COHERE_ENCODER_MIL_LINEAR_SUFFIXES:
                    if w1_policy == "all_body" or suf in COHERE_ENCODER_W2_SAFE_SUFFIXES:
                        w1_op_set.add(f"l{l_idx}_{suf}")
        if w1_op_set:
            if precision != "q4":
                raise ValueError(f"w1_ops/w1_policy requires precision='q4', got {precision!r}")
            valid_ops_w1 = expected_encoder_linear_ops(cfg)
            unknown_w1 = sorted(w1_op_set - valid_ops_w1)
            if unknown_w1:
                raise ValueError(f"w1_ops contains unknown op(s): {unknown_w1[:5]}")
            for op in sorted(w1_op_set):
                if op not in q4_plan_use:
                    q4_plan_use[op] = (PrecisionTier.W1_LUT, f"w1_lut_gs{w1_group_size}")
        if w2_policy not in ("none", "keep_down_qkv_w4", "all_body"):
            raise ValueError(f"Unsupported w2_policy {w2_policy!r}")
        if w2_group_size not in (1, 2, 4, 8, 16, 32):
            raise ValueError(f"w2_group_size must be in (1, 2, 4, 8, 16, 32), got {w2_group_size}")
        w2_op_set = set(w2_ops or ())
        if w2_policy != "none":
            for l_idx in range(cfg.enc_layers):
                for suf in COHERE_ENCODER_MIL_LINEAR_SUFFIXES:
                    if w2_policy == "all_body" or suf in COHERE_ENCODER_W2_SAFE_SUFFIXES:
                        w2_op_set.add(f"l{l_idx}_{suf}")
        if w2_op_set:
            if precision != "q4":
                raise ValueError(f"w2_ops/w2_policy requires precision='q4', got {precision!r}")
            valid_ops_w2 = expected_encoder_linear_ops(cfg)
            unknown_w2 = sorted(w2_op_set - valid_ops_w2)
            if unknown_w2:
                raise ValueError(f"w2_ops contains unknown op(s): {unknown_w2[:5]}")
            for op in sorted(w2_op_set):
                if op not in q4_plan_use:
                    q4_plan_use[op] = (PrecisionTier.W2_LUT, f"w2_lut_gs{w2_group_size}")
        w3_op_set = set(w3_ops or ())
        if w3_op_set:
            if precision != "q4":
                raise ValueError(f"w3_ops requires precision='q4', got {precision!r}")
            valid_ops_w3 = expected_encoder_linear_ops(cfg)
            unknown_w3 = sorted(w3_op_set - valid_ops_w3)
            if unknown_w3:
                raise ValueError(f"w3_ops contains unknown op(s): {unknown_w3[:5]}")
            for op in sorted(w3_op_set):
                if op not in q4_plan_use:
                    q4_plan_use[op] = (PrecisionTier.W3_LUT, "kl_sensitivity")
        unprofiled_fp8_ops: list[str] = []
        if fp8_scales:
            default_tier = (
                (PrecisionTier.W4_LINEAR if w4_linear_int4 else PrecisionTier.W4_LUT)
                if precision == "q4"
                else PrecisionTier.Q8_CHANNEL
            )
            op_tiers = {
                f"l{l_idx}_{suffix}": (
                    q4_plan_use[f"l{l_idx}_{suffix}"][0] if f"l{l_idx}_{suffix}" in q4_plan_use else default_tier
                )
                for l_idx in range(cfg.enc_layers)
                for suffix in COHERE_ENCODER_MIL_LINEAR_SUFFIXES
            }
            resolved_fp8 = resolve_encoder_op_fp8_scales(
                cfg,
                fp8_scales,
                layer_start=0,
                layer_end=cfg.enc_layers,
                require_complete=True,
                include_unprofiled=True,
            )
            mac_audit = validate_encoder_op_precision_tiers(op_tiers, resolved_fp8, precision=precision)
            unprofiled_fp8_ops = list(mac_audit["unprofiled_fp8_ops"])

        override_linear_ops: Mapping[str, np.ndarray] | None = prepacked_linear_ops
        override_biases: dict[str, np.ndarray] | None = dict(prepacked_biases) if prepacked_biases else None
        gptq_report: dict[str, object] | None = None
        if w4_linear_clip_only:
            from ane_weights.gptq import quantize_w4_linear_clipped_rtn

            res_scale_c, _ = ane_rmsnorm_exponent_gauge(cfg.rms_norm_eps, cohere_ane_residual_scale(cfg))
            ff_down_sc = float(cfg.ffn_residual_scale) * float(res_scale_c) * float(SWIGLU_DOWN_GAUGE)
            pw2_sc = float(res_scale_c) * float(PW2_DOWN_GAUGE)
            packed_clip = PackedW4LinearWeights()
            for l_idx in range(cfg.enc_layers):
                lp = f"encoder.layers.{l_idx}."
                w_q_l = weights_view[lp + "self_attn.linear_q.weight"]
                w_k_l = weights_view[lp + "self_attn.linear_k.weight"]
                qk_lift = qk_subnormal_lift_scale(w_q_l, w_k_l)
                mats = {
                    f"l{l_idx}_ff1_gu": np.concatenate(
                        [
                            weights_view[lp + "feed_forward1.gate_proj.weight"],
                            weights_view[lp + "feed_forward1.up_proj.weight"],
                        ],
                        axis=0,
                    ),
                    f"l{l_idx}_ff1_down": weights_view[lp + "feed_forward1.down_proj.weight"] * ff_down_sc,
                    f"l{l_idx}_qkv": np.concatenate(
                        [w_q_l * qk_lift, w_k_l * qk_lift, weights_view[lp + "self_attn.linear_v.weight"]],
                        axis=0,
                    ),
                    f"l{l_idx}_att_out": weights_view[lp + "self_attn.linear_out.weight"] * float(res_scale_c),
                    f"l{l_idx}_pw1": weights_view[lp + "conv.pointwise_conv1.weight"].reshape(
                        2 * cfg.enc_hidden, cfg.enc_hidden
                    ),
                    f"l{l_idx}_pw2": weights_view[lp + "conv.pointwise_conv2.weight"].reshape(
                        cfg.enc_hidden, cfg.enc_hidden
                    )
                    * pw2_sc,
                    f"l{l_idx}_ff2_gu": np.concatenate(
                        [
                            weights_view[lp + "feed_forward2.gate_proj.weight"],
                            weights_view[lp + "feed_forward2.up_proj.weight"],
                        ],
                        axis=0,
                    ),
                    f"l{l_idx}_ff2_down": weights_view[lp + "feed_forward2.down_proj.weight"] * ff_down_sc,
                }
                for op_nm, w_mat in mats.items():
                    if op_nm in q4_plan_use and q4_plan_use[op_nm][0] is not PrecisionTier.W4_LINEAR:
                        continue
                    _, q_i8, sc_f16 = quantize_w4_linear_clipped_rtn(w_mat)
                    packed_clip.set_packed(op_nm, q_i8, sc_f16)
            override_linear_ops = packed_clip
            print(
                f"[cohere_coreml] Data-free clipped W4_LINEAR quantized {len(packed_clip)} ops",
                flush=True,
            )
        if gptq_w4:
            if loaded_calib_audio is None or clean_calib_audio is None:
                raise RuntimeError("gptq_w4=True requires loaded clean and calibration audio clips")
            jlens_chan_w: np.ndarray | None = None
            jlens_report: dict[str, object] | None = None
            if gptq_jlens:
                t_jl = time.time()
                jlens_chan_w, jlens_report = fit_cohere_encoder_jlens_sensitivity(
                    model_dir,
                    clean_calib_audio,
                    delta_weights=reconciled_deltas if reconciled_deltas else None,
                    seed=gptq_calib_seed,
                )
                print(
                    f"[cohere_coreml] Fitted decoder JacobianLens ({jlens_report['n_utterances']} utts, "
                    f"{jlens_report['n_positions']} pos, L0_eff_rank={jlens_report['dec_l0_effective_rank']}, "
                    f"enc_w=[{jlens_report['enc_channel_weight_min']}, {jlens_report['enc_channel_weight_max']}]) "
                    f"in {time.time() - t_jl:.2f}s",
                    flush=True,
                )
            del clean_calib_audio

            print(
                f"[cohere_coreml] Extracting Cohere calibration hidden states from {len(loaded_calib_audio)} clip(s) "
                f"(base={raw_calib_count}, multi_condition={gptq_multi_condition}, "
                f"max_frames={gptq_max_frames_per_clip}, damp_rel={gptq_damp_rel:g}, oas={gptq_oas_shrink})...",
                flush=True,
            )
            calib_h0, chunk_weights = extract_cohere_calibration_chunks(
                weights,
                cfg,
                loaded_calib_audio,
                max_frames_per_clip=gptq_max_frames_per_clip,
                clip_weights=calib_clip_weights,
            )
            del loaded_calib_audio
            gptq_common_kw: dict[str, object] = {
                "initial_hidden_states": calib_h0,
                "damp_rel": gptq_damp_rel,
                "block_cols": gptq_block_cols,
                "actorder": gptq_actorder,
                "moment_mode": gptq_moment_mode,
                "bias_correction": gptq_bias_correction,
                "compute_rtn_baseline": gptq_compute_rtn_baseline,
                "clip_weights": chunk_weights,
                "oas_shrink": gptq_oas_shrink,
                "jlens_weighting": gptq_jlens,
                "residual_channel_weights": jlens_chan_w,
                "split_qkv_fisher": gptq_split_qkv_fisher,
                "wk_obc": gptq_wk_obc,
                "wk_use_col_weights": gptq_wk_use_col_weights,
                "per_tensor_row_scale": w4_per_tensor_row_scale,
                "static_rmsnorm": static_rmsnorm,
                "w2_group_rows": w2_group_size,
                "w1_group_rows": w1_group_size,
                "gptaq_alpha": gptq_gptaq_alpha,
                "w4_linear_int4": bool(w4_linear_int4),
                "smooth_alpha": float(gptq_smooth_alpha),
                "progress": True,
            }

            def _attach_gptq_meta(rep: dict[str, object]) -> None:
                rep["raw_calib_clips"] = raw_calib_count
                rep["multi_condition"] = bool(gptq_multi_condition)
                if jlens_report is not None:
                    rep["jacobian_lens"] = jlens_report

            override_linear_ops, override_biases, gptq_report = run_sequential_cohere_gptq_w4(
                weights_view, cfg, q4_plan=q4_plan_use, fp8_scales=fp8_scales, **gptq_common_kw
            )
            _attach_gptq_meta(gptq_report)
            raw_norm_overrides = gptq_report.pop("norm_overrides", None)
            if isinstance(raw_norm_overrides, Mapping) and raw_norm_overrides:
                weights_view = OverlayWeights(weights_view, dict(raw_norm_overrides))
            calib_pw2_fp8 = gptq_report.get("pw2_fp8_scales")
            calib_pw2_w4_err = gptq_report.get("pw2_w4_rel_act_errors")
            if isinstance(calib_pw2_fp8, Mapping) and calib_pw2_fp8:
                eff_fp8 = {**fp8_scales, **{str(k): float(v) for k, v in calib_pw2_fp8.items()}}
                if q4_plan is None and not w4_linear_int4 and isinstance(calib_pw2_w4_err, Mapping):
                    pw2_breach = any(
                        float(v) >= COHERE_Q8_MAX_SAFE_FP8_SCALE for v in calib_pw2_fp8.values()
                    ) or any(float(v) >= COHERE_W4_REL_ACT_ERR_THRESHOLD for v in calib_pw2_w4_err.values())
                    if pw2_breach:
                        rechecked_plan = build_encoder_q4_protection_plan(
                            cfg,
                            weights_view,
                            eff_fp8,
                            precision=precision,
                            layer_start=0,
                            layer_end=cfg.enc_layers,
                            w4_rel_act_errors={str(k): float(v) for k, v in calib_pw2_w4_err.items()},
                            require_complete_fp8=bool(fp8_scales),
                        )
                        if precision == "q4" and w4_per_tensor_row_scale:
                            rechecked_plan = augment_per_tensor_q8_protection_plan(
                                cfg, weights_view, eff_fp8, rechecked_plan
                            )
                        for op in sorted(w1_op_set):
                            if op not in rechecked_plan:
                                rechecked_plan[op] = (PrecisionTier.W1_LUT, f"w1_lut_gs{w1_group_size}")
                        for op in sorted(w2_op_set):
                            if op not in rechecked_plan:
                                rechecked_plan[op] = (PrecisionTier.W2_LUT, f"w2_lut_gs{w2_group_size}")
                        for op in sorted(w3_op_set):
                            if op not in rechecked_plan:
                                rechecked_plan[op] = (PrecisionTier.W3_LUT, "kl_sensitivity")
                        prev_tiers = {op: t for op, (t, _) in q4_plan_use.items()}
                        next_tiers = {op: t for op, (t, _) in rechecked_plan.items()}
                        q4_plan_use = rechecked_plan
                        if next_tiers != prev_tiers:
                            override_linear_ops, override_biases, gptq_report = run_sequential_cohere_gptq_w4(
                                weights_view, cfg, q4_plan=q4_plan_use, fp8_scales=eff_fp8, **gptq_common_kw
                            )
                            _attach_gptq_meta(gptq_report)
                    else:
                        q4_plan_use = {
                            op: (
                                tier,
                                ",".join(tok for tok in reason.split(",") if tok != "fp8=unprofiled"),
                            )
                            for op, (tier, reason) in q4_plan_use.items()
                        }
                op_tiers_cal = {
                    f"l{l_idx}_{suffix}": (
                        q4_plan_use[f"l{l_idx}_{suffix}"][0]
                        if f"l{l_idx}_{suffix}" in q4_plan_use
                        else (PrecisionTier.W4_LINEAR if w4_linear_int4 else PrecisionTier.W4_LUT)
                    )
                    for l_idx in range(cfg.enc_layers)
                    for suffix in COHERE_ENCODER_MIL_LINEAR_SUFFIXES
                }
                resolved_cal_fp8 = resolve_encoder_op_fp8_scales(
                    cfg,
                    eff_fp8,
                    layer_start=0,
                    layer_end=cfg.enc_layers,
                    require_complete=bool(fp8_scales),
                    allow_unprofiled_suffixes=frozenset(),
                    include_unprofiled=True,
                )
                cal_mac_audit = validate_encoder_op_precision_tiers(
                    op_tiers_cal, resolved_cal_fp8, precision=precision
                )
                unprofiled_fp8_ops = list(cal_mac_audit["unprofiled_fp8_ops"])
            del calib_h0
            gc.collect()
            rtn_str = (
                f" vs rtn={float(gptq_report['mean_mse_rtn']):.4e}, ratio={float(gptq_report['mse_ratio']):.3f}"
                if gptq_report["mean_mse_rtn"] is not None
                else ""
            )
            print(
                f"[cohere_coreml] GPTQ-W4 quantized {gptq_report['quantized_ops']} ops "
                f"(moment={gptq_report['moment_mode']}, oas={gptq_oas_shrink}, jlens={gptq_jlens}, "
                f"bias_corrected={gptq_report['bias_corrected_ops']}, actorder={gptq_report['actorder']}, "
                f"mean_mse={float(gptq_report['mean_mse_gptq']):.4e}{rtn_str})",
                flush=True,
            )

        n_fp16_ops = sum(1 for tier, _ in q4_plan_use.values() if tier is PrecisionTier.FP16)
        n_q8_ops = sum(1 for tier, _ in q4_plan_use.values() if tier is PrecisionTier.Q8_CHANNEL)
        n_w3_ops = sum(1 for tier, _ in q4_plan_use.values() if tier is PrecisionTier.W3_LUT)
        n_w2_ops = sum(1 for tier, _ in q4_plan_use.values() if tier is PrecisionTier.W2_LUT)
        n_w1_ops = sum(1 for tier, _ in q4_plan_use.values() if tier is PrecisionTier.W1_LUT)
        cpu_head_schema, _ = cpu_head_schema_for_policy(policy)
        cpu_head_label = {
            DecoderQ4Policy.NONE: "v2 Matrix8",
            DecoderQ4Policy.ALL: "v3 Matrix4+Matrix8",
            DecoderQ4Policy.KEEP_FFN_DOWN_I8: "v3_hybrid Matrix4+ffn.down/lm_head Matrix8",
            DecoderQ4Policy.HYBRID_W1A5: "v4_w1a5 Hybrid Matrix1(W1A5)+Matrix4+Matrix8",
        }[policy]
        print(
            f"[cohere_coreml] cpu_head.safetensors ({cpu_head_label}): {cpu_head_bytes / (1024 * 1024):.1f} MiB | "
            f"fp8_scales={len(fp8_scales)} | res_scale={cohere_ane_residual_scale(cfg)} | "
            f"protected ops: FP16={n_fp16_ops}, Q8={n_q8_ops}, W3={n_w3_ops}, W2={n_w2_ops}, W1={n_w1_ops}",
            flush=True,
        )

        report: dict[str, object] = {
            "model_type": "cohere_asr_v2",
            "cpu_head_schema": cpu_head_schema,
            "decoder_q4": policy is not DecoderQ4Policy.NONE,
            "decoder_q4_policy": policy.value,
            "multifunction": bool(multifunction),
            "w4_per_tensor_row_scale": bool(w4_per_tensor_row_scale),
            "static_rmsnorm": bool(static_rmsnorm),
            "w4_linear_int4": bool(w4_linear_int4),
            "fuse_qk_norm_rope": bool(fuse_qk_norm_rope),
            "rope_rot_half": bool(rope_rot_half),
            "cpu_head_bytes": cpu_head_bytes,
            "cpu_head_reconciliation": reconcile_report,
            "ane_residual_scale": cohere_ane_residual_scale(cfg),
            "swiglu_down_gauge": float(SWIGLU_DOWN_GAUGE),
            "pw2_down_gauge": float(PW2_DOWN_GAUGE),
            "fp8_scales_loaded": len(fp8_scales),
            "unprofiled_fp8_ops": unprofiled_fp8_ops,
            "q4_protected_ops": {op: f"{tier.value}:{reason}" for op, (tier, reason) in q4_plan_use.items()},
            "control_token_vitality": vitality,
            "enc_layers": cfg.enc_layers,
            "skipped_encoder_layers": skip_set,
            "stages": len(stage_ranges),
            "precision": precision,
            "buckets": {},
        }
        if gptq_report is not None:
            if calib_leakage_audit is not None:
                from ane_weights.interp.checkpoint import sanitize_portable_paths

                gptq_report = sanitize_portable_paths(
                    {
                        **gptq_report,
                        "calib_clip_hashes": list(calib_leakage_audit["calib_clip_hashes"]),
                        "calib_languages": list(calib_leakage_audit["calib_languages"]),
                        "leakage_audit": calib_leakage_audit,
                    }
                )
            report["gptq_w4"] = gptq_report
        stage_bytes_by_bucket: dict[int, list[int]] = {t_cap: [] for t_cap in buckets}
        if multifunction:
            import coremltools as ct

            sorted_buckets = tuple(sorted(buckets))
            stage_meta: list[tuple[str, int, int, float, Path]] = []
            with ExitStack() as tmp_stack:
                for s_idx, (l_lo, l_hi) in enumerate(stage_ranges):
                    t0 = time.time()
                    is_last = s_idx + 1 == len(stage_ranges)
                    stage_stem = "encoder" if len(stage_ranges) == 1 else f"encoder_s{s_idx}"
                    (
                        stage_fp16_ops,
                        stage_q8_ops,
                        stage_w3_ops,
                        stage_w2_ops,
                        stage_w1_ops,
                        stage_pre_pal_ops,
                    ) = _stage_op_sets(q4_plan_use, override_linear_ops, l_lo, l_hi)
                    stage_row_scales = _resolve_stage_w4_row_scales(
                        weights_view,
                        cfg,
                        l_lo=l_lo,
                        l_hi=l_hi,
                        stage_fp16_ops=stage_fp16_ops,
                        stage_q8_ops=stage_q8_ops,
                        override_linear_ops=override_linear_ops,
                        override_biases=override_biases,
                        w4_per_tensor_row_scale=w4_per_tensor_row_scale,
                    )
                    tmp_s = tmp_stack.enter_context(tempfile.TemporaryDirectory(prefix=f"cohere_{stage_stem}_mf_"))
                    desc = ct.utils.MultiFunctionDescriptor()
                    cached_luts = _initial_cached_q4_luts(precision, stage_pre_pal_ops, override_linear_ops)
                    cached_w4l = _initial_cached_w4_linear(precision, w4_linear_int4, override_linear_ops, l_lo, l_hi)
                    for b_idx, t_cap in enumerate(sorted_buckets):
                        print(
                            f"[cohere_coreml] Building shared-weight {stage_stem}:t{t_cap} L{l_lo}..L{l_hi - 1}...",
                            flush=True,
                        )
                        compressed = _build_and_compress_stage(
                            weights_view,
                            cfg,
                            precision,
                            l_lo=l_lo,
                            l_hi=l_hi,
                            t_cap=t_cap,
                            is_last=is_last,
                            override_linear_ops=override_linear_ops,
                            override_biases=override_biases,
                            stage_fp16_ops=stage_fp16_ops,
                            stage_q8_ops=stage_q8_ops,
                            stage_pre_pal_ops=stage_pre_pal_ops,
                            cached_q4_luts=cached_luts,
                            stage_w4_row_scales=stage_row_scales,
                            stage_w3_ops=stage_w3_ops,
                            stage_w2_ops=stage_w2_ops,
                            w2_group_size=w2_group_size,
                            stage_w1_ops=stage_w1_ops,
                            w1_group_size=w1_group_size,
                            static_rmsnorm=static_rmsnorm,
                            w4_linear_int4=w4_linear_int4,
                            cached_w4_linear=cached_w4l,
                            fuse_qk_norm_rope=fuse_qk_norm_rope,
                            rope_rot_half=rope_rot_half,
                        )
                        if b_idx == 0 and precision == "q4" and not w4_linear_int4:
                            cached_luts = extract_compressed_q4_luts(compressed)
                        sub_pkg = Path(tmp_s) / f"{stage_stem}_t{t_cap}.mlpackage"
                        compressed.save(str(sub_pkg))
                        desc.add_function(str(sub_pkg), src_function_name="main", target_function_name=f"t{t_cap}")
                        del compressed
                        gc.collect()
                    del cached_luts
                    desc.default_function_name = f"t{sorted_buckets[-1]}"
                    merged_pkg = Path(tmp_s) / f"{stage_stem}.mlpackage"
                    ct.utils.save_multifunction(desc, str(merged_pkg))
                    dst_mlmodelc = out_dir / f"{stage_stem}.mlmodelc"
                    if dst_mlmodelc.exists():
                        shutil.rmtree(dst_mlmodelc)
                    stage_meta.append((stage_stem, l_lo, l_hi, t0, merged_pkg))

                compile_times = _compile_mlpackages([m[4] for m in stage_meta], out_dir)

            plan_targets: list[tuple[Path, str | None]] = []
            plan_meta: list[tuple[str, int, int, int, float, float, int]] = []
            for (stage_stem, l_lo, l_hi, t0, _), compile_s in zip(stage_meta, compile_times, strict=True):
                dst_mlmodelc = out_dir / f"{stage_stem}.mlmodelc"
                size_b = sum(p.stat().st_size for p in dst_mlmodelc.rglob("*") if p.is_file())
                for t_cap in sorted_buckets:
                    plan_targets.append((dst_mlmodelc, f"t{t_cap}"))
                    plan_meta.append((stage_stem, l_lo, l_hi, t_cap, t0, compile_s, size_b))

            all_plans = inspect_compute_plans_batch(plan_targets)
            for (stage_stem, l_lo, l_hi, t_cap, t0, compile_s, size_b), plan_stats in zip(
                plan_meta, all_plans, strict=True
            ):
                fn_name = f"t{t_cap}"
                _record_stage_plan_stats(
                    report,
                    stage_bytes_by_bucket,
                    plan_stats,
                    key=f"{stage_stem}_{fn_name}",
                    label=f"{stage_stem}:{fn_name}",
                    l_lo=l_lo,
                    l_hi=l_hi,
                    t_cap=t_cap,
                    t0=t0,
                    compile_s=compile_s,
                    size_b=size_b,
                    multifunction=True,
                )
                print(
                    f"[cohere_coreml] {stage_stem}.mlmodelc[{fn_name}]: "
                    f"{plan_stats['ane_ops']}/{plan_stats['total_ops']} ANE ops, "
                    f"{size_b / (1024 * 1024):.1f} MiB shared, compiled in {compile_s:.2f}s",
                    flush=True,
                )
        else:
            job_meta: list[tuple[str, int, int, int, float, Path]] = []
            cached_luts_by_stage: dict[int, dict[str, tuple[np.ndarray, np.ndarray]]] = {}
            with ExitStack() as tmp_stack:
                for t_cap in buckets:
                    for s_idx, (l_lo, l_hi) in enumerate(stage_ranges):
                        t0 = time.time()
                        is_last = s_idx + 1 == len(stage_ranges)
                        stem = f"encoder_t{t_cap}" if len(stage_ranges) == 1 else f"encoder_s{s_idx}_t{t_cap}"
                        (
                            stage_fp16_ops,
                            stage_q8_ops,
                            stage_w3_ops,
                            stage_w2_ops,
                            stage_w1_ops,
                            stage_pre_pal_ops,
                        ) = _stage_op_sets(q4_plan_use, override_linear_ops, l_lo, l_hi)
                        stage_row_scales = _resolve_stage_w4_row_scales(
                            weights_view,
                            cfg,
                            l_lo=l_lo,
                            l_hi=l_hi,
                            stage_fp16_ops=stage_fp16_ops,
                            stage_q8_ops=stage_q8_ops,
                            override_linear_ops=override_linear_ops,
                            override_biases=override_biases,
                            w4_per_tensor_row_scale=w4_per_tensor_row_scale,
                        )
                        print(
                            f"[cohere_coreml] Building {stem} L{l_lo}..L{l_hi - 1} "
                            f"(T={t_cap}, FP16_ops={len(stage_fp16_ops)}, Q8_ops={len(stage_q8_ops)}, "
                            f"W3_ops={len(stage_w3_ops)}, W2_ops={len(stage_w2_ops)}, "
                            f"GPTQ_W4_ops={len(stage_pre_pal_ops) if stage_pre_pal_ops else 0})...",
                            flush=True,
                        )
                        stage_cached_luts = cached_luts_by_stage.get(s_idx)
                        if stage_cached_luts is None:
                            stage_cached_luts = _initial_cached_q4_luts(
                                precision, stage_pre_pal_ops, override_linear_ops
                            )
                        stage_cached_w4l = _initial_cached_w4_linear(
                            precision, w4_linear_int4, override_linear_ops, l_lo, l_hi
                        )
                        print(
                            f"[cohere_coreml] Compressing {stem} (precision={precision}, T={t_cap})...",
                            flush=True,
                        )
                        compressed = _build_and_compress_stage(
                            weights_view,
                            cfg,
                            precision,
                            l_lo=l_lo,
                            l_hi=l_hi,
                            t_cap=t_cap,
                            is_last=is_last,
                            override_linear_ops=override_linear_ops,
                            override_biases=override_biases,
                            stage_fp16_ops=stage_fp16_ops,
                            stage_q8_ops=stage_q8_ops,
                            stage_pre_pal_ops=stage_pre_pal_ops,
                            cached_q4_luts=stage_cached_luts,
                            stage_w4_row_scales=stage_row_scales,
                            stage_w3_ops=stage_w3_ops,
                            stage_w2_ops=stage_w2_ops,
                            w2_group_size=w2_group_size,
                            stage_w1_ops=stage_w1_ops,
                            w1_group_size=w1_group_size,
                            static_rmsnorm=static_rmsnorm,
                            w4_linear_int4=w4_linear_int4,
                            cached_w4_linear=stage_cached_w4l,
                            fuse_qk_norm_rope=fuse_qk_norm_rope,
                            rope_rot_half=rope_rot_half,
                        )
                        if precision == "q4" and not w4_linear_int4 and s_idx not in cached_luts_by_stage:
                            cached_luts_by_stage[s_idx] = extract_compressed_q4_luts(compressed)
                        tmp_s = tmp_stack.enter_context(tempfile.TemporaryDirectory(prefix=f"cohere_{stem}_"))
                        pkg_path = Path(tmp_s) / f"{stem}.mlpackage"
                        compressed.save(str(pkg_path))
                        dst_mlmodelc = out_dir / f"{stem}.mlmodelc"
                        if dst_mlmodelc.exists():
                            shutil.rmtree(dst_mlmodelc)
                        del compressed
                        gc.collect()
                        job_meta.append((stem, l_lo, l_hi, t_cap, t0, pkg_path))

                compile_times = _compile_mlpackages([m[5] for m in job_meta], out_dir)

            for (stem, l_lo, l_hi, t_cap, t0, _), compile_s in zip(job_meta, compile_times, strict=True):
                dst_mlmodelc = out_dir / f"{stem}.mlmodelc"
                plan_stats = inspect_compute_plan(dst_mlmodelc)
                size_b = sum(p.stat().st_size for p in dst_mlmodelc.rglob("*") if p.is_file())
                _record_stage_plan_stats(
                    report,
                    stage_bytes_by_bucket,
                    plan_stats,
                    key=stem,
                    label=stem,
                    l_lo=l_lo,
                    l_hi=l_hi,
                    t_cap=t_cap,
                    t0=t0,
                    compile_s=compile_s,
                    size_b=size_b,
                    multifunction=False,
                )
                print(
                    f"[cohere_coreml] {stem}.mlmodelc: {plan_stats['ane_ops']}/{plan_stats['total_ops']} "
                    f"ANE ops, {size_b / (1024 * 1024):.1f} MiB, compiled in {compile_s:.2f}s",
                    flush=True,
                )
    finally:
        raw_weights.close()

    report["jetsam_budget"] = validate_bundle_jetsam_budget(
        cfg, precision=precision, cpu_head_bytes=cpu_head_bytes, stage_bytes_by_bucket=stage_bytes_by_bucket
    )
    if run_weight_guard:
        report["canonical_weight_guard"] = run_canonical_weight_guard_gate(
            out_dir, ane_fp16=True, emit_receipt=emit_weight_receipt
        )
    (out_dir / "plan_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    write_cohere_bundle_manifest(out_dir, precision=precision)
    if verify_manifest_sha256:
        verify_cohere_bundle_manifest(out_dir, expected_precision=precision)
    return report


def main() -> None:
    ap = argparse.ArgumentParser(description="Plan or export Cohere Transcribe 2.0 CoreML ANE bundles")
    ap.add_argument("--variant", choices=("2b",), default="2b")
    ap.add_argument("--print-plan", action="store_true", help="Print exact stage topology & memory budget JSON")
    ap.add_argument(
        "--model",
        type=Path,
        default=None,
        help="Input directory with config.json & model.stock.safetensors",
    )
    ap.add_argument("--out", type=Path, default=None, help="Output coreml_<precision> bundle directory")
    ap.add_argument("--precision", choices=("q4", "q8"), default="q4")
    ap.add_argument("--buckets", default="112", help="Comma-separated frame capacities (e.g. '112' or '32,112')")
    ap.add_argument(
        "--multifunction",
        action="store_true",
        help=(
            "Merge multiple --buckets (e.g. '32,112') into shared-weight MultiFunction "
            ".mlmodelc files (macOS 15+/iOS 18+, 1x disk size)"
        ),
    )
    ap.add_argument(
        "--decoder-q4",
        action="store_true",
        help="Quantize decoder layer projections to block-64 Q4 (Matrix4, -39%% cpu_head size), keeping lm_head Q8",
    )
    ap.add_argument(
        "--decoder-q4-policy",
        choices=("none", "all", "keep_ffn_down_i8", "hybrid_w1a5"),
        default=None,
        help="Decoder policy: none (v2 I8), all (v3 Q4), keep_ffn_down_i8 (v3_hybrid), or hybrid_w1a5 (v4 W1A5+Q4)",
    )
    ap.add_argument(
        "--w4-per-tensor-row-scale",
        action="store_true",
        help="Use per-tensor 4-bit LUT + post-conv FP16 relative row RMS scale (g1_row_scale) for faster E5 compile",
    )
    ap.add_argument(
        "--static-rmsnorm",
        action="store_true",
        help="Hybrid static RMSNorm pre-scale (L0..L5 raw, L6..L47 + final 1/128) for faster E5 compile",
    )
    ap.add_argument(
        "--gptq-w4",
        action="store_true",
        help="Opt-in Sigma_X-GPTQ W4 quantization for W4_LUT body ops using activation Hessian calibration",
    )
    ap.add_argument(
        "--calib-dir",
        type=Path,
        default=None,
        help="Directory or manifest.json of WAV calibration clips (required with --gptq-w4 unless --calib-clips)",
    )
    ap.add_argument(
        "--calib-clips",
        type=Path,
        nargs="+",
        default=None,
        help="Explicit WAV calibration clip path(s) for --gptq-w4",
    )
    ap.add_argument(
        "--gptq-damp-rel",
        type=float,
        default=1e-2,
        help="Relative diagonal damping for Cholesky Hessian inversion in --gptq-w4",
    )
    ap.add_argument(
        "--gptq-block-cols",
        type=int,
        default=64,
        help="Column block size for --gptq-w4 Cholesky error compensation",
    )
    ap.add_argument(
        "--no-gptq-oas-shrink",
        action="store_true",
        help="Disable Centered-OAS covariance shrinkage in --gptq-w4",
    )
    ap.add_argument(
        "--no-gptq-jlens",
        action="store_true",
        help="Disable J-Lens Fisher row/frame weighting in --gptq-w4",
    )
    ap.add_argument(
        "--gptq-wk-obc",
        action="store_true",
        help="Run full OBC Cholesky compensation on K projection in split QKV --gptq-w4",
    )
    ap.add_argument(
        "--gptq-wk-use-col-weights",
        action="store_true",
        help="Weight K-projection LUT clustering by Hessian diagonal in split QKV --gptq-w4",
    )
    ap.add_argument(
        "--no-gptq-split-qkv",
        action="store_true",
        help="Use unified QKV input moment instead of split Softmax-Fisher (H_Q, H_K, H_V) in --gptq-w4",
    )
    ap.add_argument(
        "--gptq-gptaq-alpha",
        type=float,
        default=0.15,
        help="Teacher-student GPTAQ residual error cancellation gain in [0, 1] for --gptq-w4",
    )
    ap.add_argument(
        "--gptq-max-frames-per-clip",
        type=int,
        default=112,
        help="Max encoder frames per calibration chunk (matches ANE bucket cap, bounds RAM)",
    )
    ap.add_argument(
        "--no-gptq-actorder",
        action="store_true",
        help="Disable descending-Hessian-diagonal column ordering (actorder) in --gptq-w4",
    )
    ap.add_argument(
        "--gptq-moment",
        choices=("uncentered", "centered"),
        default="uncentered",
        help="Activation second-moment matrix for --gptq-w4 (default: uncentered S=E[x x^T])",
    )
    ap.add_argument(
        "--gptq-bias-correction",
        action="store_true",
        help="Apply LS bias correction b_hat = b + (W - W_q) @ mu (required for --gptq-moment centered)",
    )
    ap.add_argument(
        "--gptq-skip-rtn-diag",
        action="store_true",
        help="Skip diagnostic RTN k-means baseline pass during --gptq-w4 to speed up export",
    )
    ap.add_argument(
        "--no-gptq-multi-condition",
        action="store_true",
        help="Disable multi-condition room/cafe/reverb/low-SNR acoustic augmentation on --gptq-w4 calibration clips",
    )
    ap.add_argument(
        "--w3-ops-json",
        type=Path,
        default=None,
        help="Optional JSON file listing encoder op names to quantize to 3-bit ANE LUTs (PrecisionTier.W3_LUT)",
    )
    ap.add_argument(
        "--w2-policy",
        choices=("none", "keep_down_qkv_w4", "all_body"),
        default="none",
        help="2-bit ANE LUT policy for unprotected body ops: none, keep_down_qkv_w4 (gu+att_out+pw1+pw2 W2), all_body",
    )
    ap.add_argument(
        "--w2-group-size",
        type=int,
        choices=(1, 2, 4, 8, 16, 32),
        default=32,
        help="Output-channel group size for 2-bit ANE LUT palettization (100%% ANE offload verified across 1..32)",
    )
    ap.add_argument(
        "--w2-ops-json",
        type=Path,
        default=None,
        help="Optional JSON file listing encoder op names to quantize to 2-bit ANE LUTs (PrecisionTier.W2_LUT)",
    )
    ap.add_argument(
        "--w1-policy",
        choices=("none", "keep_down_qkv_w4", "all_body"),
        default="none",
        help="1-bit ANE LUT policy for unprotected body ops: none, keep_down_qkv_w4, all_body",
    )
    ap.add_argument(
        "--w1-group-size",
        type=int,
        choices=(1, 2, 4, 8, 16, 32),
        default=1,
        help="Output-channel group size for 1-bit ANE LUT palettization (default: 1 per-row LUT)",
    )
    ap.add_argument(
        "--w1-ops-json",
        type=Path,
        default=None,
        help="Optional JSON file listing encoder op names to quantize to 1-bit ANE LUTs (PrecisionTier.W1_LUT)",
    )
    ap.add_argument(
        "--w4-linear-int4",
        action="store_true",
        help="Compress unprotected q4 encoder ops with symmetric per-channel int4 linear quantization (zero LUT/_sc)",
    )
    ap.add_argument(
        "--fuse-qk-norm-rope",
        action="store_true",
        help="Fuse Q and K head RMSNorm and RoPE into one [1, 2*H, D, T] pass per layer",
    )
    ap.add_argument(
        "--rope-rot-half",
        action="store_true",
        help="Use shared full-width rot_half RoPE (mul*cos + mul*sin) instead of 4-mul form",
    )
    ap.add_argument(
        "--skip-enc-layers",
        default="",
        help="Optional comma-separated encoder layer indices to skip (e.g. '17,19,24,29')",
    )
    ap.add_argument(
        "--allow-missing-fp8-scales",
        action="store_true",
        help="Explicitly allow exporting without fp8_scales.safetensors (skips fp8 MAC law checks).",
    )
    args = ap.parse_args()
    cfg = CohereConfig.cohere_2b()
    if args.print_plan:
        payload = {
            "variant": args.variant,
            "stages": [
                {"name": f"encoder_s{i}", "layer_start": lo, "layer_end": hi, "outputs": ["enc_final"]}
                for i, (lo, hi) in enumerate(plan_runtime_ane_stages(cfg))
            ],
            "footprint_bytes": estimate_bundle_footprint_bytes(cfg, decoder_tier=PrecisionTier.Q8_CHANNEL),
            "classify_sample": {
                k: [r.value, t.value]
                for k, (r, t) in (
                    ("encoder.pre_encode.out.weight", classify_tensor_role("encoder.pre_encode.out.weight", cfg)),
                    (
                        "encoder.layers.0.feed_forward1.gate_proj.weight",
                        classify_tensor_role("encoder.layers.0.feed_forward1.gate_proj.weight", cfg),
                    ),
                    (
                        "encoder.layers.5.feed_forward1.gate_proj.weight",
                        classify_tensor_role("encoder.layers.5.feed_forward1.gate_proj.weight", cfg),
                    ),
                    ("aux_ctc.boundary_head.out.weight", classify_tensor_role("aux_ctc.boundary_head.out.weight", cfg)),
                    (
                        "transf_decoder._decoder.embedding.token_embedding.weight",
                        classify_tensor_role("transf_decoder._decoder.embedding.token_embedding.weight", cfg),
                    ),
                )
            },
        }
        print(json.dumps(payload, indent=2))
        return

    if args.model is None:
        ap.error("--model is required unless --print-plan is set")
    if args.gptq_w4:
        if args.precision != "q4":
            ap.error("--gptq-w4 requires --precision q4")
        if args.calib_dir is None and not args.calib_clips:
            ap.error("--gptq-w4 requires --calib-dir or --calib-clips")
    out_dir = args.out or (args.model / f"coreml_{args.precision}")
    bucket_tuple = tuple(int(x.strip()) for x in args.buckets.split(",") if x.strip())
    w3_ops_arg: set[str] | None = None
    if args.w3_ops_json is not None:
        raw_w3 = json.loads(args.w3_ops_json.read_text(encoding="utf-8"))
        w3_list = raw_w3["w3_ops"] if isinstance(raw_w3, dict) else raw_w3
        w3_ops_arg = {str(x) for x in w3_list}
    w2_ops_arg: set[str] | None = None
    if args.w2_ops_json is not None:
        raw_w2 = json.loads(args.w2_ops_json.read_text(encoding="utf-8"))
        w2_list = raw_w2["w2_ops"] if isinstance(raw_w2, dict) else raw_w2
        w2_ops_arg = {str(x) for x in w2_list}
    w1_ops_arg: set[str] | None = None
    if args.w1_ops_json is not None:
        raw_w1 = json.loads(args.w1_ops_json.read_text(encoding="utf-8"))
        w1_list = raw_w1["w1_ops"] if isinstance(raw_w1, dict) else raw_w1
        w1_ops_arg = {str(x) for x in w1_list}
    skip_layers_arg = [int(x.strip()) for x in str(args.skip_enc_layers).split(",") if x.strip()]
    export_cohere_bundle(
        args.model,
        out_dir,
        precision=args.precision,
        buckets=bucket_tuple,
        gptq_w4=args.gptq_w4,
        calib_dir=args.calib_dir,
        calib_clips=args.calib_clips,
        gptq_damp_rel=args.gptq_damp_rel,
        gptq_block_cols=args.gptq_block_cols,
        gptq_max_frames_per_clip=args.gptq_max_frames_per_clip,
        gptq_actorder=not args.no_gptq_actorder,
        gptq_moment_mode=GptqMomentMode(args.gptq_moment),
        gptq_bias_correction=args.gptq_bias_correction,
        gptq_compute_rtn_baseline=not args.gptq_skip_rtn_diag,
        gptq_multi_condition=not args.no_gptq_multi_condition,
        gptq_oas_shrink=not args.no_gptq_oas_shrink,
        gptq_jlens=not args.no_gptq_jlens,
        gptq_split_qkv_fisher=not args.no_gptq_split_qkv,
        gptq_wk_obc=args.gptq_wk_obc,
        gptq_wk_use_col_weights=args.gptq_wk_use_col_weights,
        gptq_gptaq_alpha=args.gptq_gptaq_alpha,
        decoder_q4=args.decoder_q4,
        decoder_q4_policy=args.decoder_q4_policy,
        w4_per_tensor_row_scale=args.w4_per_tensor_row_scale,
        static_rmsnorm=args.static_rmsnorm,
        w4_linear_int4=args.w4_linear_int4,
        fuse_qk_norm_rope=args.fuse_qk_norm_rope,
        rope_rot_half=args.rope_rot_half,
        w3_ops=w3_ops_arg,
        w2_ops=w2_ops_arg,
        w2_policy=args.w2_policy,
        w2_group_size=args.w2_group_size,
        w1_ops=w1_ops_arg,
        w1_policy=args.w1_policy,
        w1_group_size=args.w1_group_size,
        skip_enc_layers=skip_layers_arg or None,
        multifunction=args.multifunction,
        allow_missing_fp8_scales=args.allow_missing_fp8_scales,
    )


if __name__ == "__main__":
    main()
