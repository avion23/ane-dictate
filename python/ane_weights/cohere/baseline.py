"""Stock `CohereLabs/cohere-transcribe-2.0` checkpoint inspection and immutable baseline provenance audit."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from ane_weights.cohere.spec import CohereConfig, PrecisionTier, TensorRole, classify_tensor_role
from ane_weights.safetensors_io import (
    DERIVED_META_KEY,
    SOURCE_SHA_META_KEY,
    STAGE_META_KEY,
    read_safetensors_header,
    resolve_stock_safetensors_path,
    sha256_file,
)

COHERE_2B_REPO = "CohereLabs/cohere-transcribe-2.0"
COHERE_NANO_REPO = "CohereLabs/cohere-transcribe-2.0-nano"


@dataclass(frozen=True)
class CohereCheckpointAudit:
    checkpoint: Path
    sha256: str
    config: CohereConfig
    tensor_count: int
    role_counts: dict[str, int]
    tier_counts: dict[str, int]
    is_clean_stock: bool
    source_sha256: str | None = None
    derived_stage: str | None = None

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "checkpoint": str(self.checkpoint),
            "sha256": self.sha256,
            "enc_layers": self.config.enc_layers,
            "enc_hidden": self.config.enc_hidden,
            "dec_layers": self.config.dec_layers,
            "dec_hidden": self.config.dec_hidden,
            "residual_stream_scale": self.config.residual_stream_scale,
            "tensor_count": self.tensor_count,
            "role_counts": dict(self.role_counts),
            "tier_counts": dict(self.tier_counts),
            "is_clean_stock": self.is_clean_stock,
        }
        if self.source_sha256 is not None:
            out["source_sha256"] = self.source_sha256
        if self.derived_stage is not None:
            out["derived_stage"] = self.derived_stage
        return out


def inspect_cohere_checkpoint(model_dir: str | Path) -> CohereCheckpointAudit:
    """Audits a local Cohere Transcribe 2.0 / Nano directory without loading 4 GB of tensor bytes into RAM."""
    base = Path(model_dir)
    st_path = resolve_stock_safetensors_path(base)
    cfg_dir = base if base.is_dir() else st_path.parent
    cfg_raw = json.loads((cfg_dir / "config.json").read_text(encoding="utf-8"))
    header, _ = read_safetensors_header(st_path)
    raw_meta = header.get("__metadata__") if isinstance(header.get("__metadata__"), dict) else {}
    meta = {str(k): str(v) for k, v in raw_meta.items()}
    cfg = CohereConfig.from_hf_dict(cfg_raw, metadata=meta)
    keys = sorted(k for k in header if k != "__metadata__")
    roles: dict[str, int] = {r.value: 0 for r in TensorRole}
    tiers: dict[str, int] = {t.value: 0 for t in PrecisionTier}
    for k in keys:
        role, tier = classify_tensor_role(k, cfg)
        roles[role.value] += 1
        tiers[tier.value] += 1
    is_clean = DERIVED_META_KEY not in meta
    return CohereCheckpointAudit(
        checkpoint=st_path,
        sha256=sha256_file(st_path),
        config=cfg,
        tensor_count=len(keys),
        role_counts=roles,
        tier_counts=tiers,
        is_clean_stock=is_clean,
        source_sha256=meta.get(SOURCE_SHA_META_KEY),
        derived_stage=meta.get(STAGE_META_KEY),
    )
