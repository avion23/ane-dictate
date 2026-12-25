"""Architecture configuration, prompt specification, and W4-body vs FP16/Q8-head tensor partitioning."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from enum import StrEnum
from typing import Any

import numpy as np

COHERE_SUPPORTED_LANGUAGES: frozenset[str] = frozenset(
    {"ar", "de", "el", "en", "es", "fr", "it", "ja", "ko", "nl", "pl", "pt", "vi", "zh"}
)

# Exact 20 trained special/control tokens verified on Cohere Transcribe 2.0 checkpoints
# (excluding <|unklang|>, which works via dec.0.self_norm RMSNorm despite low raw norm, and <|nopnc|>/<|nospeech|>).
COHERE_TRAINED_CONTROL_TOKENS: tuple[str, ...] = (
    "<|startofcontext|>",
    "<|startoftranscript|>",
    "<|endoftext|>",
    "<|pnc|>",
    "<|clean|>",
    "<|verbatim|>",
    *(f"<|{lang}|>" for lang in sorted(COHERE_SUPPORTED_LANGUAGES)),
)
COHERE_SPECIAL_EMBED_OVERRIDE_TOKENS: tuple[str, ...] = (
    "\u2581",
    "<|unklang|>",
    *COHERE_TRAINED_CONTROL_TOKENS,
)
COHERE_REQUIRED_CONTROL_TOKENS: tuple[str, ...] = (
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
)


def resolve_control_vocab(
    tok_raw: Mapping[str, Any],
    dec_vocab: int,
    *,
    required_tokens: Sequence[str] = COHERE_REQUIRED_CONTROL_TOKENS,
) -> tuple[list[str], dict[str, int], set[int]]:
    """Resolves `(pieces, control_ids, special_ids)` from a parsed Hugging Face `tokenizer.json` mapping."""
    if not isinstance(tok_raw, Mapping):
        raise ValueError(f"Expected tokenizer.json root mapping, got {type(tok_raw).__name__}")
    model = tok_raw.get("model")
    vocab = model.get("vocab") if isinstance(model, Mapping) else None
    if not isinstance(vocab, Mapping):
        raise ValueError("tokenizer.json missing model.vocab mapping")
    id_to_piece: dict[int, str] = {int(tid): str(tok) for tok, tid in vocab.items()}
    special_ids: set[int] = set()
    for added in tok_raw.get("added_tokens", ()):
        if not isinstance(added, Mapping):
            continue
        tid = int(added["id"])
        id_to_piece[tid] = str(added["content"])
        if added.get("special", False):
            special_ids.add(tid)
    missing_ids = [i for i in range(dec_vocab) if i not in id_to_piece]
    if missing_ids:
        raise KeyError(f"tokenizer.json missing vocab entries for token IDs {missing_ids[:5]}")
    pieces = [id_to_piece[i] for i in range(dec_vocab)]
    piece_to_id = {p: i for i, p in enumerate(pieces)}
    control_ids: dict[str, int] = {}
    for tok in required_tokens:
        if tok not in piece_to_id:
            raise KeyError(f"Missing required Cohere control token {tok!r} in tokenizer.json")
        control_ids[tok] = piece_to_id[tok]
    return pieces, control_ids, special_ids
COHERE_ENCODER_MIL_LINEAR_SUFFIXES: tuple[str, ...] = (
    "ff1_gu",
    "ff1_down",
    "qkv",
    "att_out",
    "pw1",
    "pw2",
    "ff2_gu",
    "ff2_down",
)
COHERE_ENCODER_OP_FP8_KEYS: dict[str, tuple[str, ...]] = {
    "ff1_gu": ("feed_forward1.gate_proj", "feed_forward1.up_proj"),
    "ff1_down": ("feed_forward1.down_proj",),
    "qkv": ("self_attn.qkv_proj",),
    "att_out": ("self_attn.o_proj",),
    "pw1": ("conv.pointwise_conv1",),
    "pw2": ("conv.pointwise_conv2",),
    "ff2_gu": ("feed_forward2.gate_proj", "feed_forward2.up_proj"),
    "ff2_down": ("feed_forward2.down_proj",),
}
# Upstream Cohere `fp8_scales.safetensors` profiles 7 of the 8 fused MIL linear ops per layer
# (9 source keys x N layers, e.g. 432 keys for 48L) and omits `conv.pointwise_conv2` (`pw2`).
# Missing `pw2` entries are tracked explicitly as `None` (unprofiled) and never fabricated as `0.0`.
COHERE_ENCODER_OPTIONAL_FP8_SUFFIXES: frozenset[str] = frozenset({"pw2"})
COHERE_ENCODER_REQUIRED_FP8_SUFFIXES: frozenset[str] = frozenset(
    suffix for suffix in COHERE_ENCODER_MIL_LINEAR_SUFFIXES if suffix not in COHERE_ENCODER_OPTIONAL_FP8_SUFFIXES
)
# Data-driven W4 -> Q8 / FP16 promotion thresholds derived from WSP kurtosis, fp8_scales, and ANE MAC audits.
# Apple Silicon ANE Q8 INT8 (`constexpr_blockwise_shift_scale`) enforces TWO distinct hardware overflow laws:
#   1. Per-element input cliff (`|x_j| < 4096.0 = 2^12`): ANE applies a 2^4 = 16x input pre-scale before the
#      MAC (`4094 * 16 = 65,504 = FP16_MAX`; `4096 * 16 = 65,536 -> FP16 Inf`), poisoning every output channel
#      with `q[i, j] != 0` to `+-Inf` even when `fp8_scales` underestimates peak activations.
#   2. Running MAC accumulator limit (`+-32,768`): `linear_quantize_weights` accumulates integer-scaled `q * x`
#      (up to x127) inside the 32-bit fixed-point MAC accumulator before post-MAC `* s_c`; ops with
#      `fp8_scale >= 150` must NEVER use Q8 on ANE (high-activation spikes use FP16 directly, moderate-activation
#      body ops stay in FP16-centroid W4_LUT).
COHERE_FP16_ANE_MAC_THRESHOLD: float = 1000.0
COHERE_Q8_MAX_SAFE_FP8_SCALE: float = 150.0
COHERE_Q8_EXCESS_KURTOSIS_THRESHOLD: float = 20.0
COHERE_RANK1_ENERGY_THRESHOLD: float = 0.12
COHERE_W4_REL_ACT_ERR_THRESHOLD: float = 0.05
COHERE_ANE_RESIDUAL_SCALE: float = 2.0
COHERE_QK_MAX_LIFT: float = 16.0
# Exact power-of-two SwiGLU intermediate gauge (`1 / 16 = 0.0625 = 2^-4`, zero FP16 mantissa rounding):
# scales `u` by `1 / SWIGLU_DOWN_GAUGE` before `silu(g) * u` and multiplies `down_proj.weight` by
# `SWIGLU_DOWN_GAUGE` (leaving `down_proj.bias` unchanged). Keeps `|mid| <= 4094` below ANE's `|x_j| < 4096`
# INT8 input cliff for `|silu(g) * u| <= 65,504` (`FP16_MAX`) and avoids intermediate FP16 overflow up to `1,048,064`.
SWIGLU_DOWN_GAUGE: float = 16.0
# Exact power-of-two Conformer `conv.pointwise_conv2` (`pw2`) gauge (`1 / 4 = 0.25 = 2^-2`, zero FP16
# mantissa rounding for normal `|z| >= 2^-12`): upstream `fp8_scales.safetensors` omits `pw2`, so `pw2`
# runs in ANE Q8 INT8 across all layers of `q8` bundles and boundary/kurtosis-protected layers of `q4`
# bundles. Scaling `silu(dw)` by `1 / PW2_DOWN_GAUGE` and `pointwise_conv2.weight` by
# `conv_res_scale * PW2_DOWN_GAUGE` (leaving bias at `conv_res_scale`) preserves symmetric INT8 codes `q`
# (`s'_c = 4 * s_c`, max `|W'_pw2| = 2.16` on 2.0B << `65,504`) while lifting both
# ANE's `|x_j| < 4096` input pre-scale cliff (`-> 16,384`) and ANE's running INT8 MAC accumulator
# envelope (`|q @ z'| = |q @ z| / 4`, `fp8 < 150 -> 600`) by `4x`.
PW2_DOWN_GAUGE: float = 4.0
# Exact power-of-two CPU decoder SwiGLU gauge (2^3 = 8.0): stock Cohere 2.0B decoder layers dec.0..dec.7
# carry a 46.4x..66.4x ||up|| / ||down|| imbalance (||up|| ~ 173..260 vs ||down|| ~ 3.64..4.00, k_opt = 3).
# Pre-scaling up_proj / 8.0 and down_proj * 8.0 at cpu_head.safetensors export time is algebraically exact
# (decoder FFN is bias-free, 0 extra C++ ops) and increases ffn.down FP16 block-64 scale resolution by 8x.
DECODER_SWIGLU_GAUGE: float = 8.0
COHERE_ENCODER_W2_SAFE_SUFFIXES: frozenset[str] = frozenset({"ff1_gu", "ff2_gu", "att_out", "pw1", "pw2"})


class TranscriptMode(StrEnum):
    VERBATIM = "verbatim"
    CLEAN = "clean"


class PrecisionTier(StrEnum):
    W1_LUT = "w1_lut"
    W2_LUT = "w2_lut"
    W3_LUT = "w3_lut"
    W4_LUT = "w4_lut"
    W4_LINEAR = "w4_linear"
    Q8_CHANNEL = "q8_channel"
    FP16 = "fp16"


class DecoderQ4Policy(StrEnum):
    NONE = "none"
    ALL = "all"
    KEEP_FFN_DOWN_I8 = "keep_ffn_down_i8"
    HYBRID_W1A5 = "hybrid_w1a5"


class TensorRole(StrEnum):
    FRONTEND_HEAD = "frontend_head"
    ENCODER_BODY = "encoder_body"
    ENCODER_BOUNDARY = "encoder_boundary"
    ENCODER_NORM_CONV = "encoder_norm_conv"
    ALIGNMENT_HEAD = "alignment_head"
    BRIDGE_HEAD = "bridge_head"
    DECODER_BODY = "decoder_body"
    DECODER_NORM = "decoder_norm"
    TIED_LM_HEAD = "tied_lm_head"


@dataclass(frozen=True)
class PromptSpec:
    """Deterministic 6-token decoder prefix of `CohereAsrV2Processor` (`processor_config.json`)."""

    language: str | None = None
    transcript_mode: TranscriptMode = TranscriptMode.CLEAN
    punctuate: bool = True

    def __post_init__(self) -> None:
        if not self.punctuate:
            raise ValueError("<|nopnc|> is untrained in Cohere Transcribe 2.0; punctuate=False is unsupported")
        if self.language is not None and self.language not in COHERE_SUPPORTED_LANGUAGES:
            raise ValueError(
                f"Unsupported Cohere language {self.language!r}; expected None or one of "
                f"{sorted(COHERE_SUPPORTED_LANGUAGES)}"
            )

    def tokens(self) -> tuple[str, str, str, str, str, str]:
        lang = "<|unklang|>" if self.language is None else f"<|{self.language}|>"
        return (
            "\u2581",
            "<|startofcontext|>",
            "<|startoftranscript|>",
            "<|pnc|>",
            f"<|{self.transcript_mode.value}|>",
            lang,
        )


@dataclass(frozen=True)
class CohereConfig:
    """Typed structural dimensions of `CohereAsrV2ForConditionalGeneration` (`2.0B`)."""

    enc_hidden: int = 1280
    enc_layers: int = 48
    enc_heads: int = 8
    enc_ffn: int = 3840
    conv_kernel: int = 9
    subsampling_factor: int = 8
    subsampling_channels: int = 256
    mel_bins: int = 128
    ffn_residual_scale: float = 0.5
    rms_norm_eps: float = 2.44140625e-10
    rope_theta: float = 10000.0
    dec_vocab: int = 16384
    dec_hidden: int = 1024
    dec_layers: int = 8
    dec_q_heads: int = 8
    dec_kv_heads: int = 4
    dec_head_dim: int = 128
    dec_ffn: int = 3072
    ctc_layer: int = 8
    ctc_vocab: int = 14965
    wb_layer: int = 24
    wb_hidden: int = 256
    wb_kernel: int = 5
    wb_dilations: tuple[int, ...] = (1, 2, 4, 8)
    residual_stream_scale: float = 64.0

    @property
    def enc_head_dim(self) -> int:
        return self.enc_hidden // self.enc_heads

    @property
    def ane_stage_split_layer(self) -> int:
        """Layer boundary splitting `encoder_s0.mlmodelc` and `encoder_s1.mlmodelc` at the word-boundary tap."""
        return self.wb_layer if self.enc_layers > self.wb_layer else self.enc_layers

    @classmethod
    def cohere_2b(cls) -> CohereConfig:
        return cls()

    @classmethod
    def from_hf_dict(cls, raw: dict[str, Any], metadata: dict[str, str] | None = None) -> CohereConfig:
        if raw.get("model_type") != "cohere_asr_v2":
            raise ValueError(f"Expected model_type 'cohere_asr_v2', got {raw.get('model_type')!r}")
        enc = raw["encoder_config"]
        dec = raw["decoder_config"]
        aln = raw["alignment_head_config"]
        res_scale = float((metadata or {}).get("residual_stream_scale", "64.0"))
        return cls(
            enc_hidden=int(enc["hidden_size"]),
            enc_layers=int(enc["num_hidden_layers"]),
            enc_heads=int(enc["num_attention_heads"]),
            enc_ffn=int(enc["intermediate_size"]),
            conv_kernel=int(enc["conv_kernel_size"]),
            subsampling_factor=int(enc["subsampling_factor"]),
            subsampling_channels=int(enc["subsampling_conv_channels"]),
            mel_bins=int(enc["num_mel_bins"]),
            ffn_residual_scale=float(enc.get("feed_forward_residual_scale", 0.5)),
            rms_norm_eps=float(enc["rms_norm_eps"]),
            rope_theta=float(enc["rope_parameters"]["rope_theta"]),
            dec_vocab=int(dec["vocab_size"]),
            dec_hidden=int(dec["hidden_size"]),
            dec_layers=int(dec["num_hidden_layers"]),
            dec_q_heads=int(dec["num_attention_heads"]),
            dec_kv_heads=int(dec["num_key_value_heads"]),
            dec_head_dim=int(dec["head_dim"]),
            dec_ffn=int(dec["intermediate_size"]),
            ctc_layer=int(aln["word_timestamp_layer"]),
            ctc_vocab=int(aln["vocab_size"]),
            wb_layer=int(aln["word_boundary_layer"]),
            wb_hidden=int(aln["hidden_size"]),
            wb_kernel=int(aln["kernel_size"]),
            wb_dilations=tuple(int(d) for d in aln["word_boundary_dilations"]),
            residual_stream_scale=res_scale,
        )


def ane_rmsnorm_exponent_gauge(eps: float, residual_scale: float = 64.0) -> tuple[float, float]:
    """Exact power-of-two scale lift `(scale_factor, lifted_eps)` moving `eps` into IEEE-754 FP16 normal range.

    Because `RMSNorm_eps(lambda * x) == RMSNorm_{eps / lambda^2}(x)` for `lambda > 0`, multiplying the residual
    stream by `residual_scale = 2^6 = 64` lifts `eps = 2^-32` to `eps * 64^2 = 2^-20 ~= 9.5367e-7` (well above
    FP16 min normal `2^-14 = 6.1035e-5` once combined with unit-variance channels, and zero mantissa rounding).
    """
    if not (math.isfinite(eps) and eps > 0.0 and math.isfinite(residual_scale) and residual_scale > 0.0):
        raise ValueError(f"eps and residual_scale must be finite and > 0, got {eps}, {residual_scale}")
    return residual_scale, eps * (residual_scale * residual_scale)


def classify_tensor_role(name: str, cfg: CohereConfig) -> tuple[TensorRole, PrecisionTier]:
    """Assigns every safetensors parameter to its functional role and mixed-precision quantization tier.

    General encoder body matrices (`L1 .. L_{N-3}`) -> `W4_LUT` (4-bit group-32 palettized + LUT);
    boundary encoder layers (`L0`, `L_{N-2}`, `L_{N-1}`) & decoder projections -> `Q8_CHANNEL`;
    all heads (`pre_encode`, `aux_ctc`, `boundary_head`, `encoder_bridge`, `token_embedding`, norms, convs) -> `FP16`.
    """
    if name.startswith(("preprocessor.", "encoder.pre_encode.")):
        return TensorRole.FRONTEND_HEAD, PrecisionTier.FP16
    if name.startswith("aux_ctc."):
        tier = PrecisionTier.Q8_CHANNEL if name.endswith("heads.8.net.1.weight") else PrecisionTier.FP16
        return TensorRole.ALIGNMENT_HEAD, tier
    if name.startswith("transf_decoder._decoder.encoder_bridge."):
        return TensorRole.BRIDGE_HEAD, PrecisionTier.FP16
    if name.startswith("transf_decoder._decoder.embedding."):
        return TensorRole.TIED_LM_HEAD, PrecisionTier.FP16
    if name.startswith("encoder.final_norm."):
        return TensorRole.ENCODER_NORM_CONV, PrecisionTier.FP16
    if name.startswith("transf_decoder._decoder.final_norm."):
        return TensorRole.DECODER_NORM, PrecisionTier.FP16
    if name.startswith("encoder.layers."):
        parts = name.split(".")
        layer_idx = int(parts[2])
        is_norm_or_dw = (
            ".norm_" in name
            or ".q_norm." in name
            or ".k_norm." in name
            or ".batch_norm." in name
            or ".depthwise_conv." in name
            or name.endswith(".bias")
        )
        if is_norm_or_dw:
            return TensorRole.ENCODER_NORM_CONV, PrecisionTier.FP16
        if layer_idx in (0, cfg.enc_layers - 2, cfg.enc_layers - 1):
            return TensorRole.ENCODER_BOUNDARY, PrecisionTier.Q8_CHANNEL
        return TensorRole.ENCODER_BODY, PrecisionTier.W4_LUT
    if name.startswith("transf_decoder._decoder.layers."):
        if "_norm." in name or name.endswith(".bias"):
            return TensorRole.DECODER_NORM, PrecisionTier.FP16
        return TensorRole.DECODER_BODY, PrecisionTier.Q8_CHANNEL
    raise KeyError(f"Unrecognized CohereAsrV2 tensor key: {name!r}")


def resolve_decoder_q4_policy(
    *,
    decoder_q4: bool = False,
    decoder_q4_policy: DecoderQ4Policy | str | None = None,
) -> DecoderQ4Policy:
    """Canonical resolver for --decoder-q4 / --decoder-q4-policy (fail-closed on conflicts)."""
    if decoder_q4_policy is None:
        return DecoderQ4Policy.ALL if decoder_q4 else DecoderQ4Policy.NONE
    policy = DecoderQ4Policy(decoder_q4_policy)
    if decoder_q4 and policy is DecoderQ4Policy.NONE:
        raise ValueError("Conflicting decoder_q4=True with decoder_q4_policy='none'")
    return policy


def cpu_head_schema_for_policy(policy: DecoderQ4Policy) -> tuple[str, str]:
    """Returns (schema_version, quant_format) for cpu_head.safetensors under policy."""
    match policy:
        case DecoderQ4Policy.NONE:
            return ("cohere_cpu_head_v2", "matrix8_i8_f32")
        case DecoderQ4Policy.ALL:
            return ("cohere_cpu_head_v3", "matrix4_b64_layers_matrix8_lm_head")
        case DecoderQ4Policy.KEEP_FFN_DOWN_I8:
            return ("cohere_cpu_head_v3_hybrid", "matrix4_b64_layers_matrix8_ffn_down_lm_head")
        case DecoderQ4Policy.HYBRID_W1A5:
            return ("cohere_cpu_head_v4_w1a5", "matrix1_w1a5_b64_self_gu_matrix4_b64_cross_down_matrix8_lm_head")


def decoder_q4_policy_for_schema(schema_version: str) -> DecoderQ4Policy:
    """Maps a cpu_head.safetensors schema_version string back to its DecoderQ4Policy."""
    match schema_version:
        case "cohere_cpu_head_v2":
            return DecoderQ4Policy.NONE
        case "cohere_cpu_head_v3":
            return DecoderQ4Policy.ALL
        case "cohere_cpu_head_v3_hybrid":
            return DecoderQ4Policy.KEEP_FFN_DOWN_I8
        case "cohere_cpu_head_v4_w1a5":
            return DecoderQ4Policy.HYBRID_W1A5
        case _:
            raise ValueError(
                "Expected schema_version in ('cohere_cpu_head_v2', 'cohere_cpu_head_v3', "
                f"'cohere_cpu_head_v3_hybrid', 'cohere_cpu_head_v4_w1a5'), got {schema_version!r}"
            )


def estimate_bundle_footprint_bytes(
    cfg: CohereConfig,
    *,
    decoder_tier: PrecisionTier = PrecisionTier.Q8_CHANNEL,
    decoder_q4_policy: DecoderQ4Policy | str | None = None,
) -> dict[str, int]:
    """Closed-form byte footprint of a `cohere_cpu_head_v2` + mixed-precision CoreML ANE bundle."""
    # Per encoder layer linear weights: 2 * 3 * (H * F) [two SwiGLU FFNs] + 4 * (H * H) [QKVO] + 3 * (H * H) [PW1/2]
    h, f = cfg.enc_hidden, cfg.enc_ffn
    enc_linear_params_per_layer = 6 * h * f + 7 * h * h
    n_boundary = min(3, cfg.enc_layers)
    n_w4_layers = max(0, cfg.enc_layers - n_boundary)
    # W4 group-32 LUT: 0.5 bytes/weight + 16 FP16 centroids (32 bytes) per 32*h block
    w4_groups = (n_w4_layers * enc_linear_params_per_layer) // (32 * h)
    enc_w4_bytes = (n_w4_layers * enc_linear_params_per_layer) // 2 + w4_groups * 32
    enc_boundary_q8_bytes = n_boundary * enc_linear_params_per_layer + n_boundary * 13 * h * 2
    enc_norm_dw_fp16_bytes = cfg.enc_layers * (6 * h + h * cfg.conv_kernel) * 2 + h * 2
    # cohere_cpu_head_v2 frontend: F32 mel/depthwise/biases + F16 pointwise & sub.out.w [enc_hidden, 4096]
    sc = cfg.subsampling_channels
    frontend_bytes = (cfg.mel_bins * 257 + 400 + sc * 9 * 3 + sc * 5 + h) * 4 + (2 * sc**2 + h * 4096) * 2
    # aux_ctc and boundary_head are stripped in v2; encoder_bridge is folded directly into cross.kv [2*q_dim, h].
    ctc_wb_bridge_bytes = 0
    dh, df = cfg.dec_hidden, cfg.dec_ffn
    q_dim = cfg.dec_q_heads * cfg.dec_head_dim
    kv_dim = cfg.dec_kv_heads * cfg.dec_head_dim
    dec_linear_per_layer = (
        (q_dim + 2 * kv_dim) * dh  # self.qkv
        + dh * q_dim  # self.o
        + q_dim * dh  # cross.q
        + (2 * q_dim) * h  # cross.kv (folded encoder_bridge, full q_heads MHA)
        + dh * q_dim  # cross.o
        + (2 * df) * dh  # ffn.gu
        + dh * df  # ffn.down
    )
    dec_scale_rows_per_layer = (q_dim + 2 * kv_dim) + dh + q_dim + (2 * q_dim) + dh + (2 * df) + dh
    dec_norm_floats_per_layer = 3 * dh + 4 * cfg.dec_head_dim
    dec_total_linear = cfg.dec_layers * dec_linear_per_layer
    dec_meta_bytes = cfg.dec_layers * (dec_scale_rows_per_layer + dec_norm_floats_per_layer) * 4
    if decoder_q4_policy is not None:
        pol = DecoderQ4Policy(decoder_q4_policy)
        norm_bytes = cfg.dec_layers * dec_norm_floats_per_layer * 4
        q4_sites = [
            ((q_dim + 2 * kv_dim), dh),
            (dh, q_dim),
            (q_dim, dh),
            (2 * q_dim, h),
            (dh, q_dim),
            (2 * df, dh),
        ]
        down_site = (dh, df)
        if pol is DecoderQ4Policy.NONE:
            dec_body_bytes = dec_total_linear + dec_meta_bytes
        elif pol is DecoderQ4Policy.ALL:
            per_layer_q4 = sum((r * c) // 2 + r * (c // 64) * 2 for r, c in (*q4_sites, down_site))
            dec_body_bytes = cfg.dec_layers * per_layer_q4 + norm_bytes
        elif pol is DecoderQ4Policy.HYBRID_W1A5:
            w1_sites = [((q_dim + 2 * kv_dim), dh), (dh, q_dim), (2 * df, dh)]
            q4_keep_sites = [(q_dim, dh), (2 * q_dim, h), (dh, q_dim), down_site]
            per_layer_w1 = sum(
                (((r + 31) // 32) * 32 * c) // 8 + 2 * r * (c // 64) * 2 + c * 2 for r, c in w1_sites
            )
            per_layer_q4 = sum((r * c) // 2 + r * (c // 64) * 2 for r, c in q4_keep_sites)
            per_layer_all_q4 = sum((r * c) // 2 + r * (c // 64) * 2 for r, c in (*q4_sites, down_site))
            n_w1_layers = sum(1 for li in range(cfg.dec_layers) if is_decoder_w1a5_layer(li, cfg.dec_layers))
            n_q4_layers = cfg.dec_layers - n_w1_layers
            dec_body_bytes = n_w1_layers * (per_layer_w1 + per_layer_q4) + n_q4_layers * per_layer_all_q4 + norm_bytes
        else:
            per_layer_q4 = sum((r * c) // 2 + r * (c // 64) * 2 for r, c in q4_sites)
            per_layer_down_i8 = down_site[0] * down_site[1] + down_site[0] * 4
            dec_body_bytes = cfg.dec_layers * (per_layer_q4 + per_layer_down_i8) + norm_bytes
        tied_lm_head_bytes = cfg.dec_vocab * dh + cfg.dec_vocab * 4
    elif decoder_tier is PrecisionTier.W4_LUT:
        dec_body_bytes = dec_total_linear // 2 + (dec_total_linear // (32 * dh)) * 32 + dec_meta_bytes
        tied_lm_head_bytes = (cfg.dec_vocab * dh) // 2 + ((cfg.dec_vocab * dh) // (32 * dh)) * 32
    else:
        dec_body_bytes = dec_total_linear + dec_meta_bytes
        tied_lm_head_bytes = cfg.dec_vocab * dh + cfg.dec_vocab * 4
    n_special_overrides = len(COHERE_SPECIAL_EMBED_OVERRIDE_TOKENS)
    special_override_bytes = n_special_overrides * (2 + dh * 4) + dh * 4
    tied_lm_head_total = tied_lm_head_bytes + special_override_bytes
    total = (
        enc_w4_bytes
        + enc_boundary_q8_bytes
        + enc_norm_dw_fp16_bytes
        + frontend_bytes
        + ctc_wb_bridge_bytes
        + dec_body_bytes
        + tied_lm_head_total
    )
    return {
        "encoder_w4_body_bytes": enc_w4_bytes,
        "encoder_boundary_q8_bytes": enc_boundary_q8_bytes,
        "encoder_norm_dw_fp16_bytes": enc_norm_dw_fp16_bytes,
        "frontend_fp16_bytes": frontend_bytes,
        "alignment_and_bridge_heads_bytes": ctc_wb_bridge_bytes,
        "decoder_body_bytes": dec_body_bytes,
        "tied_lm_head_bytes": tied_lm_head_total,
        "total_bytes": total,
    }


class RemappedWeights(Mapping[str, np.ndarray]):
    """Read-only weight mapping that skips selected encoder layers and re-indexes surviving ones `0..N'-1`."""

    def __init__(self, base: Mapping[str, np.ndarray], kept_layers: Sequence[int]) -> None:
        self._base = base
        self._kept = tuple(int(i) for i in kept_layers)
        self._rev: dict[int, int] = {src: dst for dst, src in enumerate(self._kept)}

    def _map_key(self, key: str) -> str:
        prefix = "encoder.layers."
        if key.startswith(prefix):
            rest = key[len(prefix) :]
            dot = rest.find(".")
            if dot > 0 and rest[:dot].isdigit():
                new_l = int(rest[:dot])
                if 0 <= new_l < len(self._kept):
                    return f"{prefix}{self._kept[new_l]}{rest[dot:]}"
                raise KeyError(f"Remapped encoder layer index {new_l} out of range [0, {len(self._kept)})")
        return key

    def __getitem__(self, key: str) -> np.ndarray:
        return self._base[self._map_key(key)]

    def __contains__(self, key: object) -> bool:
        if not isinstance(key, str):
            return False
        try:
            mapped = self._map_key(key)
        except KeyError:
            return False
        return mapped in self._base

    def __iter__(self):
        prefix = "encoder.layers."
        for k in self._base:
            if k.startswith(prefix):
                rest = k[len(prefix) :]
                dot = rest.find(".")
                if dot > 0 and rest[:dot].isdigit():
                    src_l = int(rest[:dot])
                    if src_l not in self._rev:
                        continue
                    yield f"{prefix}{self._rev[src_l]}{rest[dot:]}"
                    continue
            yield k

    def __len__(self) -> int:
        return sum(1 for _ in self)


def remap_fp8_scales(fp8_scales: Mapping[str, float], kept_layers: Sequence[int]) -> dict[str, float]:
    """Remaps `fp8_scales.safetensors` keys from original encoder layer indices to surviving `0..N'-1` indices."""
    rev = {int(src): dst for dst, src in enumerate(kept_layers)}
    out: dict[str, float] = {}
    for k, v in fp8_scales.items():
        dot = k.find(".")
        if dot > 0 and k[:dot].isdigit():
            src_l = int(k[:dot])
            if src_l in rev:
                out[f"{rev[src_l]}{k[dot:]}"] = float(v)
        else:
            out[k] = float(v)
    return out


COHERE_STATIC_RMSNORM_UNSCALED_LAYERS: int = 6
COHERE_STATIC_RMSNORM_SCALE: float = 1.0 / 128.0


def cohere_uses_rmsnorm_peak_guard(cfg: CohereConfig) -> bool:
    """Returns True when ANE residual-stream sink peaks require peak-guarded scale-invariant RMSNorm.

    All 2.0B encoders (48L stock and 40..47L layer-pruned derivatives) produce massive activation-sink
    frames (|h| ~ 1,000..21,000 >> sqrt(FP16_MAX) = 255.94), so unguarded `h * h` overflows FP16 to +Inf
    and `rsqrt(+Inf) = 0.0` zeroes the entire sink frame. Shares the exact `enc_layers >= 40` domain
    boundary with `cohere_ane_residual_scale` and `plan_runtime_ane_stages`.
    """
    return cfg.enc_layers >= 40


def cohere_ane_rmsnorm_static_scale(cfg: CohereConfig, layer_idx: int) -> float | None:
    """Exact power-of-two static pre-scale for hybrid ANE RMSNorm (`None` = unguarded).

    Measured across 48L x 4 norms on multilingual speech + quiet/noise/silence edges in `res_scale=2.0` gauge:
    `L0..L5` stay <= 110.4 (`110.4^2 = 12,186 << FP16_MAX`), while `L6..L47` + `final_norm` reach `13,878.5`
    (`2^-7 = 1/128` handles up to `|x| = 32,752` with zero mantissa rounding and 2.36x overflow margin).
    """
    if not cohere_uses_rmsnorm_peak_guard(cfg):
        return None
    if int(layer_idx) < COHERE_STATIC_RMSNORM_UNSCALED_LAYERS:
        return None
    return COHERE_STATIC_RMSNORM_SCALE


def cohere_ane_residual_scale(cfg: CohereConfig) -> float:
    """Safe power-of-two ANE residual-stream gauge scale.

    2.0B (48L, and 40..48L layer-pruned derivatives) unscaled sink frames reach |h| ~ 6,740 (and
    L45.ff1.down_proj adds ~3,715 unscaled), so res_scale = 8.0 pushes Stage 2 past FP16_MAX (65,504)
    while res_scale = 2.0 keeps peaks <= ~21,000 (3x margin) and L0 h^2 ~ 0.02 (>300x FP16 min normal).
    Shallower configs (< 40L) keep `cfg.residual_stream_scale`.
    """
    if cohere_uses_rmsnorm_peak_guard(cfg):
        return float(min(cfg.residual_stream_scale, COHERE_ANE_RESIDUAL_SCALE))
    return float(cfg.residual_stream_scale)


def qk_subnormal_lift_scale(w_q: np.ndarray, w_k: np.ndarray, *, max_lift: float = COHERE_QK_MAX_LIFT) -> float:
    """Exact power-of-two lift (<= 16.0) on Q/K projections before q_norm/k_norm to eliminate FP16 subnormals.

    Capped at 16x (never 32x) so worst-case q^2 sums stay well below ANE_M2_ACC_LIMIT (32,768).
    """
    peak = max(float(np.max(np.abs(w_q))), float(np.max(np.abs(w_k))))
    if not (math.isfinite(peak) and peak > 0.0):
        return 1.0
    raw = 2.0 / peak
    if raw < 2.0:
        return 1.0
    pow2 = 2.0 ** math.floor(math.log2(raw))
    return float(min(max_lift, pow2))


def plan_runtime_ane_stages(cfg: CohereConfig, *, max_layers_per_stage: int = 24) -> list[tuple[int, int]]:
    """Single-source-of-truth ANE stage ranges (6x<=8L for 40..48L 2.0B; 1-stage when <= max_layers_per_stage)."""
    if cfg.enc_layers <= max_layers_per_stage:
        return [(0, cfg.enc_layers)]
    step = 8 if cfg.enc_layers >= 40 else max_layers_per_stage
    return [(s, min(cfg.enc_layers, s + step)) for s in range(0, cfg.enc_layers, step)]


def _excess_kurtosis(arr: np.ndarray) -> float:
    raw = np.asarray(arr)
    sq = np.array(raw, dtype=np.float64, copy=True).ravel()
    if not bool(np.all(np.isfinite(sq))):
        raise ValueError("Non-finite weight values encountered in _excess_kurtosis")
    if sq.size < 16:
        return 0.0
    sq -= float(np.mean(sq))
    sq *= sq
    var = float(np.mean(sq))
    if var <= 1e-24:
        return 0.0
    m4 = float(np.dot(sq, sq)) / float(sq.size)
    return m4 / (var * var) - 3.0


def top1_singular_energy_ratio(arr: np.ndarray, *, n_iters: int = 16) -> float:
    """Fast deterministic subspace power-iteration estimate of top-1 singular energy `s_0^2 / ||W||_F^2`."""
    raw64 = np.asarray(arr, dtype=np.float64)
    if not bool(np.all(np.isfinite(raw64))):
        raise ValueError("Non-finite weight values encountered in top1_singular_energy_ratio")
    if raw64.ndim < 2:
        return 0.0
    mat64 = raw64.reshape(raw64.shape[0], -1)
    n_rows, n_cols = mat64.shape
    if min(n_rows, n_cols) < 2:
        return 0.0
    row_sq = np.sum(mat64 * mat64, axis=1, dtype=np.float64)
    frob2 = float(np.sum(row_sq))
    if frob2 <= 1e-24:
        return 0.0
    scale = math.sqrt(frob2)
    mat2 = (mat64 / scale).astype(np.float32)
    frob2 = 1.0
    k = min(4, n_rows, n_cols)
    v = np.empty((n_cols, k), dtype=np.float32)
    v[:, 0] = mat2[int(np.argmax(row_sq))]
    if k >= 2:
        v[:, 1] = 1.0
    if k >= 3:
        v[0::2, 2] = 1.0
        v[1::2, 2] = -1.0
    if k >= 4:
        rng = np.random.default_rng(20261208)
        for col_i in range(3, k):
            v[:, col_i] = rng.normal(size=(n_cols,)).astype(np.float32)
    q_v, _ = np.linalg.qr(v, mode="reduced")
    if q_v.shape[1] == 0:
        return 0.0
    for _ in range(n_iters):
        u = mat2 @ q_v
        u_nrm = np.linalg.norm(u, axis=0, keepdims=True)
        if not np.any(u_nrm > 0.0):
            return 0.0
        u *= np.where(u_nrm > 0.0, 1.0 / np.maximum(u_nrm, 1e-30), 0.0).astype(np.float32)
        q_v, _ = np.linalg.qr(mat2.T @ u, mode="reduced")
        if q_v.shape[1] == 0:
            return 0.0
    s0 = float(np.linalg.norm(mat2 @ q_v, 2))
    return float(min(1.0, (s0 * s0) / frob2))


def expected_cpu_head_v2_keys(cfg: CohereConfig) -> frozenset[str]:
    """Exact tensor allowlist consumed by `src/asr/cohere/cohere_loader.cpp::load_cohere_cpu_head` (v2 Matrix8).

    Eternal Law: any dead/unreferenced weight (e.g. `aux_ctc`, duplicate FP16 embeddings) or missing key fails
    loudly before `cpu_head.safetensors` is written.
    """
    keys: set[str] = {
        "mel.filters",
        "mel.window",
        "sub.conv0.w",
        "sub.conv0.b",
        "sub.dw1.w",
        "sub.dw1.b",
        "sub.pw1.w",
        "sub.pw1.b",
        "sub.dw2.w",
        "sub.dw2.b",
        "sub.pw2.w",
        "sub.pw2.b",
        "sub.out.w",
        "sub.out.b",
        "dec.lm_head.q",
        "dec.lm_head.scale",
        "dec.embed_special.ids",
        "dec.embed_special.vecs",
        "dec.final_norm",
    }
    for i in range(cfg.dec_layers):
        p = f"dec.{i}."
        keys.update(
            {
                p + "self_norm",
                p + "self.qkv.q",
                p + "self.qkv.scale",
                p + "self.o.q",
                p + "self.o.scale",
                p + "self.qn",
                p + "self.kn",
                p + "cross_norm",
                p + "cross.q.q",
                p + "cross.q.scale",
                p + "cross.kv.q",
                p + "cross.kv.scale",
                p + "cross.o.q",
                p + "cross.o.scale",
                p + "cross.qn",
                p + "cross.kn",
                p + "ffn_norm",
                p + "ffn.gu.q",
                p + "ffn.gu.scale",
                p + "ffn.down.q",
                p + "ffn.down.scale",
            }
        )
    return frozenset(keys)


def expected_cpu_head_v3_keys(cfg: CohereConfig) -> frozenset[str]:
    """Exact tensor allowlist for v3 Q4_b64 decoder layers + Matrix8 lm_head (`cpu_head.safetensors`)."""
    v2 = expected_cpu_head_v2_keys(cfg)
    out: set[str] = set()
    for k in v2:
        if k.startswith("dec.") and not k.startswith("dec.lm_head.") and k.endswith(".q"):
            out.add(k[:-2] + ".q4")
        elif k.startswith("dec.") and not k.startswith("dec.lm_head.") and k.endswith(".scale"):
            out.add(k[:-6] + ".s4")
        else:
            out.add(k)
    return frozenset(out)


def expected_cpu_head_v3_hybrid_keys(cfg: CohereConfig) -> frozenset[str]:
    """Exact tensor allowlist for v3_hybrid Q4_b64 decoder layers keeping ffn.down and lm_head in Matrix8 INT8."""
    v2 = expected_cpu_head_v2_keys(cfg)
    out: set[str] = set()
    for k in v2:
        is_i8_site = k.startswith("dec.lm_head.") or ".ffn.down." in k
        if k.startswith("dec.") and not is_i8_site and k.endswith(".q"):
            out.add(k[:-2] + ".q4")
        elif k.startswith("dec.") and not is_i8_site and k.endswith(".scale"):
            out.add(k[:-6] + ".s4")
        else:
            out.add(k)
    return frozenset(out)


COHERE_DECODER_W1A5_SITES: frozenset[str] = frozenset({"self.qkv", "self.o", "ffn.gu"})


def is_decoder_w1a5_layer(layer_idx: int, dec_layers: int) -> bool:
    """Protects boundary entry/exit decoder layers (L0 and L_{N-1}) in Q4_b64 when dec_layers >= 3."""
    if dec_layers <= 2:
        return True
    return 0 < layer_idx < (dec_layers - 1)


def expected_cpu_head_v4_w1a5_keys(cfg: CohereConfig) -> frozenset[str]:
    """Exact tensor allowlist for v4_w1a5 Hybrid 1-Bit SVID+FBI (interior self.qkv/self.o/ffn.gu W1A5, rest Q4)."""
    v2 = expected_cpu_head_v2_keys(cfg)
    out: set[str] = set()
    for k in v2:
        if k.startswith("dec.") and not k.startswith("dec.lm_head.") and (k.endswith(".q") or k.endswith(".scale")):
            base = k[:-2] if k.endswith(".q") else k[:-6]
            _, li_str, site = base.split(".", 2)
            if site in COHERE_DECODER_W1A5_SITES and is_decoder_w1a5_layer(int(li_str), cfg.dec_layers):
                for suf in (".w1", ".s1", ".b1", ".g1"):
                    out.add(base + suf)
            else:
                out.add(base + (".q4" if k.endswith(".q") else ".s4"))
        else:
            out.add(k)
    return frozenset(out)


def expected_cpu_head_keys_for_policy(cfg: CohereConfig, policy: DecoderQ4Policy) -> frozenset[str]:
    """Returns the exact cpu_head.safetensors tensor allowlist for policy."""
    match policy:
        case DecoderQ4Policy.NONE:
            return expected_cpu_head_v2_keys(cfg)
        case DecoderQ4Policy.ALL:
            return expected_cpu_head_v3_keys(cfg)
        case DecoderQ4Policy.KEEP_FFN_DOWN_I8:
            return expected_cpu_head_v3_hybrid_keys(cfg)
        case DecoderQ4Policy.HYBRID_W1A5:
            return expected_cpu_head_v4_w1a5_keys(cfg)


def resolve_encoder_op_fp8_scales(
    cfg: CohereConfig,
    fp8_scales: Mapping[str, float],
    *,
    layer_start: int = 0,
    layer_end: int | None = None,
    require_complete: bool = False,
    allow_unprofiled_suffixes: frozenset[str] = COHERE_ENCODER_OPTIONAL_FP8_SUFFIXES,
    include_unprofiled: bool = False,
) -> dict[str, float | None]:
    """Maps each fused MIL encoder linear op `l{i}_{suffix}` to its peak scalar `fp8_scale` (or `None` if unprofiled).

    - Never fabricates `0.0` for missing ops (e.g. unprofiled `pw2` in upstream 432-key `fp8_scales.safetensors`).
    - Always fails loudly on non-finite/negative scales, partially profiled fused ops (`gate_proj` without `up_proj`),
      or non-empty `fp8_scales` matching zero ops in `[layer_start, layer_end)`.
    - When `require_complete=True`, every expected profiled op outside `allow_unprofiled_suffixes` must be present
      or `ValueError` is raised, and any allowed unprofiled op is returned explicitly as `None`.
    """
    hi = cfg.enc_layers if layer_end is None else layer_end
    if not fp8_scales:
        if require_complete:
            raise ValueError(
                f"fp8_scales is empty; cannot validate required profiled ops for layers {layer_start}..{hi - 1}"
            )
        if include_unprofiled:
            return {
                f"l{l_idx}_{suffix}": None
                for l_idx in range(layer_start, hi)
                for suffix in COHERE_ENCODER_MIL_LINEAR_SUFFIXES
            }
        return {}

    emit_none = include_unprofiled or require_complete
    resolved: dict[str, float | None] = {}
    matched_keys = 0
    missing_required: list[str] = []
    partial_fused: list[str] = []

    for l_idx in range(layer_start, hi):
        p = f"encoder.layers.{l_idx}."
        sp = f"{l_idx}."
        for suffix in COHERE_ENCODER_MIL_LINEAR_SUFFIXES:
            op_name = f"l{l_idx}_{suffix}"
            bases = COHERE_ENCODER_OP_FP8_KEYS[suffix]
            hits: list[float] = []
            missing_bases: list[str] = []
            for base in bases:
                base_hits = [float(fp8_scales[k]) for k in (f"{sp}{base}", f"{p}{base}") if k in fp8_scales]
                if base_hits:
                    if not all(math.isfinite(v) and v >= 0.0 for v in base_hits):
                        raise ValueError(f"Non-finite or negative fp8_scale for {op_name} ({base}): {base_hits}")
                    hits.extend(base_hits)
                else:
                    missing_bases.append(base)
            if hits and missing_bases:
                partial_fused.append(f"{op_name}(missing={','.join(missing_bases)})")
                continue
            if not hits:
                if suffix in allow_unprofiled_suffixes:
                    if emit_none:
                        resolved[op_name] = None
                elif require_complete:
                    missing_required.append(op_name)
                elif emit_none:
                    resolved[op_name] = None
                continue
            matched_keys += len(hits)
            resolved[op_name] = max(hits)

    if partial_fused:
        raise ValueError(
            f"fp8_scales has partially profiled fused encoder op(s) (missing sibling projection): "
            f"{partial_fused[:8]}"
        )
    if matched_keys == 0:
        raise ValueError(
            f"fp8_scales contained {len(fp8_scales)} keys but 0 matched layers {layer_start}..{hi - 1} "
            f"(sample keys: {sorted(fp8_scales)[:3]})"
        )
    if missing_required:
        raise ValueError(
            f"fp8_scales missing {len(missing_required)} required profiled encoder op(s) in layers "
            f"{layer_start}..{hi - 1}: {missing_required[:8]}"
        )
    return resolved


def validate_encoder_op_precision_tiers(
    op_tiers: Mapping[str, PrecisionTier],
    op_fp8_scales: Mapping[str, float | None],
    *,
    precision: str,
    fp16_threshold: float = COHERE_FP16_ANE_MAC_THRESHOLD,
    q8_max_safe_fp8: float = COHERE_Q8_MAX_SAFE_FP8_SCALE,
) -> dict[str, Any]:
    """Eternal Law: enforces ANE Q8 `fp8 < 150` MAC law & massive-activation `fp8 >= 1000` FP16 law on exported ops."""
    if precision not in ("q4", "q8"):
        raise ValueError(f"Unsupported Cohere precision {precision!r}; expected 'q4' or 'q8'")

    tier_counts = {tier.value: 0 for tier in PrecisionTier}
    for tier in op_tiers.values():
        tier_counts[tier.value] += 1

    violations: list[str] = []
    if precision == "q8" and (
        tier_counts[PrecisionTier.W4_LUT.value] > 0
        or tier_counts[PrecisionTier.W4_LINEAR.value] > 0
        or tier_counts[PrecisionTier.W3_LUT.value] > 0
        or tier_counts[PrecisionTier.W2_LUT.value] > 0
        or tier_counts[PrecisionTier.W1_LUT.value] > 0
    ):
        violations.append(
            f"q8 bundle unexpectedly contains {tier_counts[PrecisionTier.W4_LUT.value]} W4_LUT / "
            f"{tier_counts[PrecisionTier.W4_LINEAR.value]} W4_LINEAR / "
            f"{tier_counts[PrecisionTier.W3_LUT.value]} W3_LUT / {tier_counts[PrecisionTier.W2_LUT.value]} W2_LUT / "
            f"{tier_counts[PrecisionTier.W1_LUT.value]} W1_LUT ops"
        )
    if (
        precision == "q4"
        and tier_counts[PrecisionTier.W4_LUT.value] == 0
        and tier_counts[PrecisionTier.W4_LINEAR.value] == 0
        and tier_counts[PrecisionTier.W3_LUT.value] == 0
        and tier_counts[PrecisionTier.W2_LUT.value] == 0
        and tier_counts[PrecisionTier.W1_LUT.value] == 0
    ):
        violations.append("q4 bundle contains 0 W4_LUT/W4_LINEAR/W3_LUT/W2_LUT/W1_LUT ops")

    max_q8_fp8 = 0.0
    max_q8_op: str | None = None
    fp8_ge_150_ops = 0
    fp8_ge_1000_ops = 0
    unprofiled_ops: list[str] = []

    for op_name, tier in sorted(op_tiers.items()):
        fp8 = op_fp8_scales.get(op_name)
        if fp8 is None:
            unprofiled_ops.append(op_name)
            continue
        if not (math.isfinite(fp8) and fp8 >= 0.0):
            raise ValueError(f"Non-finite or negative fp8_scale for {op_name}: {fp8}")
        if fp8 >= q8_max_safe_fp8:
            fp8_ge_150_ops += 1
        if fp8 >= fp16_threshold:
            fp8_ge_1000_ops += 1
        if tier is PrecisionTier.Q8_CHANNEL:
            if fp8 >= max_q8_fp8:
                max_q8_fp8 = fp8
                max_q8_op = op_name
            if fp8 >= q8_max_safe_fp8:
                violations.append(
                    f"ANE Q8 MAC law VIOLATED on {op_name}: placed in Q8_CHANNEL with fp8_scale={fp8:.1f} "
                    f">= {q8_max_safe_fp8:g}"
                )
        if fp8 >= fp16_threshold and tier is not PrecisionTier.FP16:
            violations.append(
                f"ANE FP16 massive-activation law VIOLATED on {op_name}: placed in {tier.value} "
                f"with fp8_scale={fp8:.1f} >= {fp16_threshold:g}"
            )
        if precision == "q8" and fp8 >= q8_max_safe_fp8 and tier is not PrecisionTier.FP16:
            violations.append(
                f"ANE q8 protection law VIOLATED on {op_name}: placed in {tier.value} "
                f"with fp8_scale={fp8:.1f} >= {q8_max_safe_fp8:g}"
            )

    if violations:
        raise ValueError("; ".join(violations))

    return {
        "precision": precision,
        "total_linear_ops": len(op_tiers),
        "tier_counts": tier_counts,
        "fp8_checked_ops": sum(1 for op in op_tiers if op_fp8_scales.get(op) is not None),
        "unprofiled_fp8_ops": unprofiled_ops,
        "unprofiled_fp8_count": len(unprofiled_ops),
        "fp8_ge_150_ops": fp8_ge_150_ops,
        "fp8_ge_1000_ops": fp8_ge_1000_ops,
        "max_q8_fp8_scale": round(max_q8_fp8, 3),
        "max_q8_fp8_op": max_q8_op,
    }


def build_encoder_q4_protection_plan(
    cfg: CohereConfig,
    weights: Mapping[str, np.ndarray],
    fp8_scales: Mapping[str, float] | None = None,
    *,
    precision: str = "q4",
    layer_start: int = 0,
    layer_end: int | None = None,
    fp16_threshold: float = COHERE_FP16_ANE_MAC_THRESHOLD,
    q8_max_safe_fp8: float = COHERE_Q8_MAX_SAFE_FP8_SCALE,
    kurtosis_threshold: float = COHERE_Q8_EXCESS_KURTOSIS_THRESHOLD,
    rank1_energy_threshold: float = COHERE_RANK1_ENERGY_THRESHOLD,
    pw2_down_gauge: float = PW2_DOWN_GAUGE,
    w4_rel_act_errors: Mapping[str, float] | None = None,
    w4_rel_act_err_threshold: float = COHERE_W4_REL_ACT_ERR_THRESHOLD,
    require_complete_fp8: bool = False,
    require_complete_weights: bool = False,
) -> dict[str, tuple[PrecisionTier, str]]:
    """Data-driven protection table (`W4 -> Q8 | FP16` for `q4`; `Q8 -> FP16` for `q8`) for fused MIL encoder ops.

    Hardware law (empirically verified on M4 ANE vs CPU):
      - `Q8_CHANNEL` (`constexpr_blockwise_shift_scale`, int8) applies a `2^4 = 16x` input pre-scale before the
        MAC (hard per-element input ceiling `|x_j| < 4096.0 = 2^12`, since `4096 * 16 = 65,536 -> FP16 Inf`) AND
        accumulates integer-scaled `q * x` (up to x127) inside the +-32,768 ANE fixed-point MAC accumulator before
        post-MAC `* s_c`. `SWIGLU_DOWN_GAUGE = 16.0` eliminates the `|x_j| >= 4096` cliff on SwiGLU `down_proj`
        intermediates, and ops with `fp8_scale >= 150` MUST NOT be placed in Q8 on ANE.
      - `PW2_DOWN_GAUGE = 4.0` pre-scales `silu(dw)` by `1 / 4` before `conv.pointwise_conv2` (`pw2`), providing
        `4x` activation and ANE MAC headroom (calibrated 2.0B `gauged_fp8 <= 64.7 < 150` across all 48 layers).
        Smooth `pw2` body layers with `kurt < kurtosis_threshold * pw2_down_gauge` (`80.0`) and low post-`W4`
        relative residual error (`< w4_rel_act_err_threshold`) safely remain in group-32 `W4_LUT`, while extreme
        heavy-tail `pw2` outliers (`L35`, `L36`) and boundary layers (`L0`, `L_{N-2}`, `L_{N-1}`) stay `Q8_CHANNEL`.
      - In `q8` mode, EVERY op with `fp8_scale >= 150` is promoted to `FP16` (zero x127 MAC amplification).
      - In `q4` mode, massive-activation ops (`fp8_scale >= 1000`) use `FP16`; smooth body ops with
        `150 <= fp8_scale < 1000` safely remain in FP16-centroid `W4_LUT`; boundary layers, heavy-tail ops,
        rank-1 spikes (`s_0^2 / ||W||_F^2 >= max(0.12, 3*MP)`), and ops exceeding `w4_rel_act_err_threshold`
        use `Q8_CHANNEL` when `fp8_scale < 150`, else `FP16`.
    """
    if precision not in ("q4", "q8"):
        raise ValueError(f"Unsupported Cohere precision {precision!r}; expected 'q4' or 'q8'")
    if not (math.isfinite(pw2_down_gauge) and pw2_down_gauge >= 1.0):
        raise ValueError(f"pw2_down_gauge must be finite and >= 1.0, got {pw2_down_gauge}")
    if not (math.isfinite(w4_rel_act_err_threshold) and w4_rel_act_err_threshold > 0.0):
        raise ValueError(f"w4_rel_act_err_threshold must be finite and > 0.0, got {w4_rel_act_err_threshold}")
    hi = cfg.enc_layers if layer_end is None else layer_end
    if w4_rel_act_errors:
        valid_ops = {
            f"l{i}_{suf}" for i in range(cfg.enc_layers) for suf in COHERE_ENCODER_MIL_LINEAR_SUFFIXES
        }
        for op_k, err_v in w4_rel_act_errors.items():
            if op_k not in valid_ops:
                raise ValueError(f"w4_rel_act_errors contains unknown Cohere encoder op {op_k!r}")
            fv = float(err_v)
            if not (math.isfinite(fv) and fv >= 0.0):
                raise ValueError(f"Non-finite or negative w4_rel_act_error for {op_k}: {err_v}")
    has_fp8 = bool(fp8_scales)
    op_fp8 = resolve_encoder_op_fp8_scales(
        cfg,
        fp8_scales or {},
        layer_start=layer_start,
        layer_end=hi,
        require_complete=require_complete_fp8,
        include_unprofiled=has_fp8,
    )
    protected: dict[str, tuple[PrecisionTier, str]] = {}

    for l_idx in range(layer_start, hi):
        p = f"encoder.layers.{l_idx}."
        op_weight_keys: dict[str, tuple[str, ...]] = {
            "ff1_gu": (p + "feed_forward1.gate_proj.weight", p + "feed_forward1.up_proj.weight"),
            "ff1_down": (p + "feed_forward1.down_proj.weight",),
            "qkv": (p + "self_attn.linear_q.weight", p + "self_attn.linear_k.weight", p + "self_attn.linear_v.weight"),
            "att_out": (p + "self_attn.linear_out.weight",),
            "pw1": (p + "conv.pointwise_conv1.weight",),
            "pw2": (p + "conv.pointwise_conv2.weight",),
            "ff2_gu": (p + "feed_forward2.gate_proj.weight", p + "feed_forward2.up_proj.weight"),
            "ff2_down": (p + "feed_forward2.down_proj.weight",),
        }
        for suffix, w_keys in op_weight_keys.items():
            op_name = f"l{l_idx}_{suffix}"
            reasons: list[str] = []
            max_fp8: float | None = op_fp8.get(op_name)
            if max_fp8 is not None:
                if max_fp8 >= fp16_threshold:
                    reasons.append(f"fp8={max_fp8:.0f}")
                elif precision == "q8" and max_fp8 >= q8_max_safe_fp8:
                    reasons.append(f"fp8_q8_unsafe={max_fp8:.0f}")
            if precision == "q4":
                eff_kurt_threshold = kurtosis_threshold * pw2_down_gauge if suffix == "pw2" else kurtosis_threshold
                present_keys = [k for k in w_keys if k in weights]
                if require_complete_weights and len(present_keys) < len(w_keys):
                    missing_k = [k for k in w_keys if k not in weights]
                    raise ValueError(
                        f"Missing or partially supplied fused encoder weight(s) for {op_name}: "
                        f"present={present_keys}, missing={missing_k}"
                    )
                present_w = [weights[k] for k in present_keys]
                if present_w:
                    for wk, w_arr in zip(present_keys, present_w, strict=True):
                        w64 = np.asarray(w_arr, dtype=np.float64)
                        if not bool(np.all(np.isfinite(w64))):
                            raise ValueError(f"Non-finite encoder weight in {wk} ({op_name})")
                        if float(np.sum(w64 * w64)) <= 1e-24:
                            raise ValueError(f"Dead all-zero encoder weight in {wk} ({op_name})")
                    max_kurt = max(_excess_kurtosis(w) for w in present_w)
                    if max_kurt >= eff_kurt_threshold:
                        reasons.append(f"kurt={max_kurt:.1f}")
                    max_r1 = max(top1_singular_energy_ratio(w) for w in present_w)
                    min_dim = min(min(w.shape[0], int(np.prod(w.shape[1:]))) for w in present_w if w.ndim >= 2)
                    max_dim = max(max(w.shape[0], int(np.prod(w.shape[1:]))) for w in present_w if w.ndim >= 2)
                    mp_edge = ((1.0 + math.sqrt(min_dim / max(max_dim, 1))) ** 2) / max(min_dim, 1)
                    if max_r1 >= max(rank1_energy_threshold, 3.0 * mp_edge):
                        reasons.append(f"r1={max_r1:.3f}")
                if w4_rel_act_errors is not None and op_name in w4_rel_act_errors:
                    rel_err = float(w4_rel_act_errors[op_name])
                    if rel_err >= w4_rel_act_err_threshold:
                        reasons.append(f"w4_act_err={rel_err:.4f}")
            if l_idx in (0, cfg.enc_layers - 2, cfg.enc_layers - 1):
                reasons.append("boundary")
            if not reasons:
                continue
            # Never assign Q8 INT8 to an op whose activation peak * 127 threatens ANE's +-32,768 MAC limit.
            if max_fp8 is not None and max_fp8 >= q8_max_safe_fp8:
                tier = PrecisionTier.FP16
            else:
                tier = PrecisionTier.Q8_CHANNEL
                if has_fp8 and max_fp8 is None:
                    reasons.append("fp8=unprofiled")
            protected[op_name] = (tier, ",".join(reasons))
    return protected


def augment_per_tensor_q8_protection_plan(
    cfg: CohereConfig,
    weights: Mapping[str, np.ndarray],
    fp8_scales: Mapping[str, float] | None,
    base_plan: Mapping[str, tuple[PrecisionTier, str]],
    *,
    max_extra_bytes: int = 62 * 1024 * 1024,
    q8_max_safe_fp8: float = COHERE_Q8_MAX_SAFE_FP8_SCALE,
    kurtosis_threshold: float = COHERE_Q8_EXCESS_KURTOSIS_THRESHOLD,
) -> dict[str, tuple[PrecisionTier, str]]:
    """Deterministically promotes Q8-safe W4 ops under per-tensor row-scale mode within a Jetsam byte budget.

    `Q8_CHANNEL` compiles at parity with `g1_row_scale` (zero compile penalty), while spending unused Jetsam
    headroom eliminates the highest-error `pw2` and middle-stage (`s1`) `qkv`/`pw2` ops. Never promotes an op
    already in `base_plan` or with `fp8_scale >= q8_max_safe_fp8` (150.0).
    """
    if max_extra_bytes < 0:
        raise ValueError(f"max_extra_bytes must be >= 0, got {max_extra_bytes}")
    out = dict(base_plan)
    if max_extra_bytes == 0:
        return out
    has_fp8 = bool(fp8_scales)
    op_fp8 = resolve_encoder_op_fp8_scales(
        cfg,
        fp8_scales or {},
        layer_start=0,
        layer_end=cfg.enc_layers,
        require_complete=False,
        include_unprofiled=has_fp8,
    )
    third = cfg.enc_layers // 3
    s1_lo = third
    s1_hi = 2 * third
    stage_max_extra = (16 * 1024 * 1024, 80 * 1024 * 1024, 24 * 1024 * 1024)
    stage_used = [0, 0, 0]

    def _stage_idx(l_idx: int) -> int:
        if l_idx < s1_lo:
            return 0
        if l_idx < s1_hi:
            return 1
        return 2

    def _op_keys(l_idx: int, suf: str) -> tuple[str, ...]:
        p = f"encoder.layers.{l_idx}."
        if suf == "pw2":
            return (p + "conv.pointwise_conv2.weight",)
        if suf == "qkv":
            return (
                p + "self_attn.linear_q.weight",
                p + "self_attn.linear_k.weight",
                p + "self_attn.linear_v.weight",
            )
        raise ValueError(f"Unsupported augmentation suffix: {suf!r}")

    def _extra_bytes(w_keys: tuple[str, ...]) -> int:
        total_elems = 0
        total_rows = 0
        for wk in w_keys:
            if wk in weights:
                arr = weights[wk]
                total_elems += int(arr.size)
                total_rows += int(arr.shape[0])
        if total_elems == 0:
            return 0
        return total_elems // 2 + total_rows * 2

    def _is_eligible(op_name: str, w_keys: tuple[str, ...]) -> bool:
        if op_name in out:
            return False
        max_fp8 = op_fp8.get(op_name)
        if max_fp8 is not None and max_fp8 >= q8_max_safe_fp8:
            return False
        return all(wk in weights for wk in w_keys)

    candidates: list[tuple[int, float, int, str, int, int, str]] = []
    for l_idx in range(cfg.enc_layers):
        st = _stage_idx(l_idx)
        pw2_op = f"l{l_idx}_pw2"
        pw2_keys = _op_keys(l_idx, "pw2")
        if _is_eligible(pw2_op, pw2_keys):
            ex_b = _extra_bytes(pw2_keys)
            if ex_b > 0:
                max_kurt = max(_excess_kurtosis(weights[k]) for k in pw2_keys)
                if max_kurt >= kurtosis_threshold:
                    candidates.append((0, -max_kurt, l_idx, pw2_op, st, ex_b, "q8_pt_budget:pw2_kurt"))
                elif st == 1:
                    candidates.append((2, float(l_idx), l_idx, pw2_op, st, ex_b, "q8_pt_budget:s1_pw2"))
        qkv_op = f"l{l_idx}_qkv"
        qkv_keys = _op_keys(l_idx, "qkv")
        if _is_eligible(qkv_op, qkv_keys):
            ex_b = _extra_bytes(qkv_keys)
            if ex_b > 0:
                if st == 1:
                    candidates.append((1, float(l_idx), l_idx, qkv_op, st, ex_b, "q8_pt_budget:s1_qkv"))
                elif st == 2:
                    max_kurt = max(_excess_kurtosis(weights[k]) for k in qkv_keys)
                    max_r1 = max(top1_singular_energy_ratio(weights[k]) for k in qkv_keys)
                    score = max_kurt + 10.0 * max_r1
                    candidates.append((3, -score, l_idx, qkv_op, st, ex_b, "q8_pt_budget:s2_qkv_rank"))

    candidates.sort(key=lambda item: (item[0], item[1], item[2], item[3]))
    used_total = 0
    for _prio, _tie, _l_idx, op_name, st, ex_b, reason in candidates:
        if used_total + ex_b > max_extra_bytes:
            continue
        if stage_used[st] + ex_b > stage_max_extra[st]:
            continue
        out[op_name] = (PrecisionTier.Q8_CHANNEL, reason)
        used_total += ex_b
        stage_used[st] += ex_b
    return out


def _resolve_vitality_subset_ids(
    n_vocab: int,
    control_ids: Mapping[str, int],
    pieces: Sequence[str] | None,
    required_tokens: Sequence[str],
) -> tuple[list[int], list[str], list[int]]:
    unused_ids = (
        [
            idx
            for idx, piece in enumerate(pieces)
            if idx < n_vocab and piece.startswith("<|spltoken") and piece.endswith("|>")
        ]
        if pieces is not None
        else []
    )
    req_list = list(required_tokens)
    req_ids: list[int] = []
    for tok in req_list:
        if tok not in control_ids:
            raise KeyError(f"Missing required control token {tok!r} in control_ids")
        req_ids.append(int(control_ids[tok]))
    return unused_ids, req_list, req_ids


def _finish_control_token_vitality(
    row_norms: np.ndarray,
    unused_ids: Sequence[int],
    unused_rows_f64: np.ndarray | None,
    req_list: Sequence[str],
    req_ids: Sequence[int],
    req_rows_f64: np.ndarray | None,
    *,
    min_norm_ratio: float,
    max_unused_centroid_cos: float,
    max_pairwise_control_cos: float = 0.985,
) -> dict[str, object]:
    if not bool(np.all(np.isfinite(row_norms))):
        raise ValueError("Non-finite embedding row norm(s) in control-token vitality audit")
    median_norm = float(np.median(row_norms))
    if not (math.isfinite(median_norm) and median_norm > 0.0):
        raise ValueError(f"Non-finite or zero median embedding norm: {median_norm}")
    floor = min_norm_ratio * median_norm

    unused_centroid: np.ndarray | None = None
    if unused_rows_f64 is not None and len(unused_ids) >= 4:
        centroid = np.mean(unused_rows_f64, axis=0)
        c_norm = float(np.linalg.norm(centroid))
        if math.isfinite(c_norm) and c_norm > 1e-12:
            unused_centroid = (centroid / c_norm).astype(np.float64)

    weak: dict[str, float] = {}
    collapsed_cos: dict[str, float] = {}
    checked: dict[str, float] = {}
    max_cos_seen = 0.0
    for idx_t, tok in enumerate(req_list):
        tid = req_ids[idx_t]
        n = float(row_norms[tid])
        checked[tok] = round(n, 6)
        if not math.isfinite(n) or n < floor:
            weak[tok] = round(n, 6)
        if unused_centroid is not None and req_rows_f64 is not None and math.isfinite(n) and n > 1e-12:
            cos = float(np.dot(req_rows_f64[idx_t], unused_centroid) / n)
            max_cos_seen = max(max_cos_seen, cos)
            if not math.isfinite(cos) or cos > max_unused_centroid_cos:
                collapsed_cos[tok] = round(cos, 4)
    if weak:
        raise ValueError(
            f"Untrained/collapsed Cohere control token(s) below {min_norm_ratio:.2f}x median norm "
            f"({floor:.5f}): {weak}"
        )
    if collapsed_cos:
        raise ValueError(
            f"Untrained Cohere control token(s) aligned with unused <|spltoken*|> centroid "
            f"(cos > {max_unused_centroid_cos:.2f}): {collapsed_cos}"
        )

    max_pair_cos: float | None = None
    if req_rows_f64 is not None and len(req_list) >= 2:
        if not bool(np.all(np.isfinite(req_rows_f64))):
            raise ValueError("Non-finite control-token embedding vector(s)")
        r_norms = np.linalg.norm(req_rows_f64, axis=1, keepdims=True)
        unit_req = req_rows_f64 / np.maximum(r_norms, 1e-12)
        gram = unit_req @ unit_req.T
        collinear_pairs: dict[str, float] = {}
        peak_pair = -1.0
        for i in range(len(req_list)):
            for j in range(i + 1, len(req_list)):
                c_ij = float(gram[i, j])
                if c_ij > peak_pair:
                    peak_pair = c_ij
                if not math.isfinite(c_ij) or c_ij > max_pairwise_control_cos:
                    collinear_pairs[f"{req_list[i]}~{req_list[j]}"] = round(c_ij, 4)
        if collinear_pairs:
            raise ValueError(
                f"Collinear/collapsed Cohere control token pair(s) "
                f"(cos > {max_pairwise_control_cos:.3f}): {collinear_pairs}"
            )
        max_pair_cos = round(peak_pair, 4)

    return {
        "median_vocab_norm": round(median_norm, 6),
        "floor_norm": round(floor, 6),
        "checked_count": len(checked),
        "min_checked_norm": min(checked.values()) if checked else 0.0,
        "unused_spltoken_count": len(unused_ids),
        "max_unused_centroid_cos": round(max_cos_seen, 4) if unused_centroid is not None else None,
        "max_pairwise_control_cos": max_pair_cos,
    }


def validate_control_token_vitality(
    embed_weight: np.ndarray,
    control_ids: Mapping[str, int],
    *,
    pieces: Sequence[str] | None = None,
    required_tokens: Sequence[str] = COHERE_TRAINED_CONTROL_TOKENS,
    min_norm_ratio: float = 0.50,
    max_unused_centroid_cos: float = 0.50,
    max_pairwise_control_cos: float = 0.985,
) -> dict[str, object]:
    """Eternal Law: verifies every trained prompt/language control token sits above the untrained embedding floor,
    stays geometrically separated from the unused `<|spltoken*|>` init centroid, and remains pairwise distinct.

    `<|unklang|>` is intentionally omitted from `required_tokens` because Cohere's official auto-LID works via
    `dec.0.self_norm` RMSNorm direction even though its raw embedding norm is near the init floor.
    """
    raw = np.asarray(embed_weight)
    if raw.ndim != 2 or raw.shape[0] < 16:
        raise ValueError(f"Expected 2D embedding weight [V, D], got {raw.shape}")
    n_vocab = int(raw.shape[0])
    row_norms = np.empty(n_vocab, dtype=np.float32)
    for r0 in range(0, n_vocab, 8192):
        r1 = min(n_vocab, r0 + 8192)
        blk = np.asarray(raw[r0:r1], dtype=np.float32)
        row_norms[r0:r1] = np.sqrt(np.einsum("ij,ij->i", blk, blk))
    unused_ids, req_list, req_ids = _resolve_vitality_subset_ids(n_vocab, control_ids, pieces, required_tokens)
    unused_rows = np.array(raw[unused_ids], dtype=np.float64, copy=True) if len(unused_ids) >= 4 else None
    req_rows = np.array(raw[req_ids], dtype=np.float64, copy=True) if req_ids else None
    del raw, embed_weight
    return _finish_control_token_vitality(
        row_norms,
        unused_ids,
        unused_rows,
        req_list,
        req_ids,
        req_rows,
        min_norm_ratio=min_norm_ratio,
        max_unused_centroid_cos=max_unused_centroid_cos,
        max_pairwise_control_cos=max_pairwise_control_cos,
    )


def validate_matrix8_control_token_vitality(
    lm_q: np.ndarray,
    lm_scale: np.ndarray,
    special_ids: np.ndarray,
    special_vecs: np.ndarray,
    control_ids: Mapping[str, int],
    *,
    pieces: Sequence[str] | None = None,
    required_tokens: Sequence[str] = COHERE_TRAINED_CONTROL_TOKENS,
    min_norm_ratio: float = 0.50,
    max_unused_centroid_cos: float = 0.50,
    max_pairwise_control_cos: float = 0.985,
) -> dict[str, object]:
    """Zero-materialization Matrix8 `dec.lm_head` + FP32 `dec.embed_special` vitality check (~20 MiB vs 1.3 GiB)."""
    if lm_q.ndim != 2 or lm_q.shape[0] < 16 or lm_scale.shape != (lm_q.shape[0],):
        raise ValueError(f"Incompatible Matrix8 lm_head shapes: q={lm_q.shape}, scale={lm_scale.shape}")
    n_vocab = int(lm_q.shape[0])
    row_norms = np.empty(n_vocab, dtype=np.float32)
    for r0 in range(0, n_vocab, 8192):
        r1 = min(n_vocab, r0 + 8192)
        blk = lm_q[r0:r1].astype(np.float32)
        row_norms[r0:r1] = np.abs(lm_scale[r0:r1]) * np.sqrt(np.einsum("ij,ij->i", blk, blk))
    row_norms[special_ids] = np.linalg.norm(special_vecs.astype(np.float32, copy=False), axis=1)
    sp_map = {int(tid): idx_s for idx_s, tid in enumerate(special_ids.tolist())}
    unused_ids, req_list, req_ids = _resolve_vitality_subset_ids(n_vocab, control_ids, pieces, required_tokens)

    def _copy_rows(
        ids_seq: Sequence[int],
        q_mat: np.ndarray,
        scale_vec: np.ndarray,
        sp_vecs: np.ndarray,
    ) -> np.ndarray:
        arr_ids = np.asarray(ids_seq, dtype=np.int64)
        rows = (q_mat[arr_ids].astype(np.float32) * scale_vec[arr_ids, None]).astype(np.float64)
        for out_i, tid in enumerate(ids_seq):
            ov_i = sp_map.get(int(tid))
            if ov_i is not None:
                rows[out_i] = sp_vecs[ov_i].astype(np.float64)
        return rows

    unused_rows = _copy_rows(unused_ids, lm_q, lm_scale, special_vecs) if len(unused_ids) >= 4 else None
    req_rows = _copy_rows(req_ids, lm_q, lm_scale, special_vecs) if req_ids else None
    # Release all caller mmap views before raising any validation error so exception tracebacks never pin mmap buffers.
    del lm_q, lm_scale, special_ids, special_vecs
    return _finish_control_token_vitality(
        row_norms,
        unused_ids,
        unused_rows,
        req_list,
        req_ids,
        req_rows,
        min_norm_ratio=min_norm_ratio,
        max_unused_centroid_cos=max_unused_centroid_cos,
        max_pairwise_control_cos=max_pairwise_control_cos,
    )


def validate_bundle_jetsam_budget(
    cfg: CohereConfig,
    *,
    precision: str,
    cpu_head_bytes: int,
    stage_bytes_by_bucket: Mapping[int, Sequence[int]],
) -> dict[str, int]:
    """Eternal Law: enforces hard iOS Jetsam & ANECompilerService XPC byte ceilings on exported bundles."""
    if precision not in ("q4", "q8"):
        raise ValueError(f"Unsupported precision: {precision!r}")
    if type(cpu_head_bytes) is not int or cpu_head_bytes <= 0 or not stage_bytes_by_bucket:
        raise ValueError("Jetsam gate requires measured positive head and encoder sizes")
    _ = cfg
    if precision == "q4":
        cpu_head_max = 185 * 1024 * 1024
        stage_max = 440 * 1024 * 1024
        single_bucket_max = 1280 * 1024 * 1024
    else:
        cpu_head_max = 185 * 1024 * 1024
        stage_max = 820 * 1024 * 1024
        single_bucket_max = 2400 * 1024 * 1024

    if cpu_head_bytes > cpu_head_max:
        raise ValueError(
            f"Jetsam gate FAILED: cpu_head.safetensors is {cpu_head_bytes / (1024 * 1024):.1f} MiB "
            f"(limit {cpu_head_max / (1024 * 1024):.0f} MiB)"
        )
    max_single_bucket = 0
    max_stage = 0
    for cap, sizes in stage_bytes_by_bucket.items():
        if not sizes or any(type(sz) is not int or sz <= 0 for sz in sizes):
            raise ValueError(f"Jetsam gate requires positive stage sizes for T={cap}")
        for idx, sz in enumerate(sizes):
            max_stage = max(max_stage, sz)
            if sz > stage_max:
                raise ValueError(
                    f"Jetsam gate FAILED: bucket T={cap} stage {idx} is {sz / (1024 * 1024):.1f} MiB "
                    f"(limit {stage_max / (1024 * 1024):.0f} MiB)"
                )
        total_b = cpu_head_bytes + sum(sizes)
        max_single_bucket = max(max_single_bucket, total_b)
        if total_b > single_bucket_max:
            raise ValueError(
                f"Jetsam gate FAILED: bucket T={cap} total bundle is {total_b / (1024 * 1024):.1f} MiB "
                f"(limit {single_bucket_max / (1024 * 1024):.0f} MiB)"
            )
    return {
        "cpu_head_bytes": cpu_head_bytes,
        "max_stage_bytes": max_stage,
        "max_single_bucket_bytes": max_single_bucket,
        "single_bucket_limit_bytes": single_bucket_max,
    }
