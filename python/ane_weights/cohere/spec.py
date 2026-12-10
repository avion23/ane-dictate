"""Architecture configuration, prompt specification, and W4-body vs FP16/Q8-head tensor partitioning."""

from __future__ import annotations

import math
from dataclasses import dataclass
from enum import StrEnum
from typing import Any

COHERE_SUPPORTED_LANGUAGES: frozenset[str] = frozenset(
    {"ar", "de", "el", "en", "es", "fr", "it", "ja", "ko", "nl", "pl", "pt", "vi", "zh"}
)


class TranscriptMode(StrEnum):
    VERBATIM = "verbatim"
    CLEAN = "clean"


class PrecisionTier(StrEnum):
    W4_LUT = "w4_lut"
    Q8_CHANNEL = "q8_channel"
    FP16 = "fp16"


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
        if self.language is not None and self.language not in COHERE_SUPPORTED_LANGUAGES:
            raise ValueError(
                f"Unsupported Cohere language {self.language!r}; expected None or one of "
                f"{sorted(COHERE_SUPPORTED_LANGUAGES)}"
            )

    def tokens(self) -> tuple[str, str, str, str, str, str]:
        pnc = "<|pnc|>" if self.punctuate else "<|nopnc|>"
        lang = "<|unklang|>" if self.language is None else f"<|{self.language}|>"
        return (
            "\u2581",
            "<|startofcontext|>",
            "<|startoftranscript|>",
            pnc,
            f"<|{self.transcript_mode.value}|>",
            lang,
        )


@dataclass(frozen=True)
class CohereConfig:
    """Typed structural dimensions of `CohereAsrV2ForConditionalGeneration` (`2.0B` and `2.0-nano`)."""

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
    def cohere_nano(cls) -> CohereConfig:
        return cls(enc_hidden=768, enc_layers=24, enc_ffn=2304, dec_layers=4, wb_layer=18)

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


def estimate_bundle_footprint_bytes(
    cfg: CohereConfig,
    *,
    decoder_tier: PrecisionTier = PrecisionTier.Q8_CHANNEL,
) -> dict[str, int]:
    """Closed-form byte footprint of a mixed-precision Cohere bundle (`W4` general body + `FP16/Q8` heads)."""
    # Per encoder layer linear weights: 2 * 3 * (H * F) [two SwiGLU FFNs] + 4 * (H * H) [QKVO] + 3 * (H * H) [PW1/2]
    h, f = cfg.enc_hidden, cfg.enc_ffn
    enc_linear_params_per_layer = 6 * h * f + 7 * h * h
    n_boundary = min(3, cfg.enc_layers)
    n_w4_layers = max(0, cfg.enc_layers - n_boundary)
    # W4 group-32 LUT: 0.5 bytes/weight + 16 FP16 centroids (32 bytes) per 32*h block
    w4_groups = (n_w4_layers * enc_linear_params_per_layer) // (32 * h)
    enc_w4_bytes = (n_w4_layers * enc_linear_params_per_layer) // 2 + w4_groups * 32
    enc_boundary_q8_bytes = n_boundary * enc_linear_params_per_layer + n_boundary * 13 * h * 2
    enc_norm_dw_fp16_bytes = cfg.enc_layers * (6 * h + h * cfg.conv_kernel) * 2
    frontend_fp16_bytes = (cfg.subsampling_channels * 9 * 3 + 2 * cfg.subsampling_channels**2 + h * 4096) * 2
    ctc_wb_bridge_bytes = (
        cfg.ctc_vocab * h  # Q8 layer-8 CTC head
        + (cfg.wb_hidden * h + cfg.wb_hidden * cfg.mel_bins * cfg.wb_kernel + 4 * cfg.wb_hidden**2 * 6) * 2
        + cfg.dec_hidden * h * 2  # FP16 encoder_bridge
    )
    dh, df = cfg.dec_hidden, cfg.dec_ffn
    kv_dim = cfg.dec_kv_heads * cfg.dec_head_dim
    dec_linear_per_layer = (2 * dh * dh + 2 * kv_dim * dh) + (4 * dh * dh) + (3 * dh * df)
    dec_total_linear = cfg.dec_layers * dec_linear_per_layer
    if decoder_tier is PrecisionTier.W4_LUT:
        dec_body_bytes = dec_total_linear // 2 + (dec_total_linear // (32 * dh)) * 32
    else:
        dec_body_bytes = dec_total_linear
    tied_lm_head_fp16_bytes = cfg.dec_vocab * dh * 2
    total = (
        enc_w4_bytes
        + enc_boundary_q8_bytes
        + enc_norm_dw_fp16_bytes
        + frontend_fp16_bytes
        + ctc_wb_bridge_bytes
        + dec_body_bytes
        + tied_lm_head_fp16_bytes
    )
    return {
        "encoder_w4_body_bytes": enc_w4_bytes,
        "encoder_boundary_q8_bytes": enc_boundary_q8_bytes,
        "encoder_norm_dw_fp16_bytes": enc_norm_dw_fp16_bytes,
        "frontend_fp16_bytes": frontend_fp16_bytes,
        "alignment_and_bridge_heads_bytes": ctc_wb_bridge_bytes,
        "decoder_body_bytes": dec_body_bytes,
        "tied_lm_head_fp16_bytes": tied_lm_head_fp16_bytes,
        "total_bytes": total,
    }
