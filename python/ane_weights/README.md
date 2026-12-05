# ANE Weight Analysis, GPTQ & Export Pipeline (`python/ane_weights/` & `export/`)

## What
Offline Python tooling (`uv run ane-weights`) and CoreML exporter ([`export/parakeet_coreml.py`](../../export/parakeet_coreml.py)) that inspect, gauge-canonicalize, sensitivity-profile, GPTQ-quantize (`q8`/`q4`), and audit Parakeet TDT 0.6B v3 weights for Apple Neural Engine execution.

## Why
Naive FP16/Q8/Q4 export triggers ANE fixed-point `±32,768` accumulator overflows, sticky-`Inf` LayerNorm explosions, and BatchNorm-folded depthwise conv activation amplification (`~200×` SiLU/sigmoid distortion).

## How
- **Stage 0–5 Pipeline ([`pipeline.py`](pipeline.py)):**
  - **Published shipped bundle truth:** Uses **Stage 0 + Stage 1 (`algebraic_gauges_only`) + Stage 4 (`suppress_breath_subspace` + CMA-ES head refinement) + Stage 5 (`optimize_q8_row_clipping`)**. Stage 2 (`ane_ste_distill`) was **cleanly rolled back in Stage 3** in both code and `pipeline_report.json` (`ln_guard="all"` conflict).
  - `PipelineConfig` exposes all evaluation/optimization caps explicitly (`max_human`, `max_tts`, `max_quiet`, `max_nonspeech`, `audit_speech_clips`, `cma_clips`, `cma_max_evals`) with zero hidden magic literals.
- **Direct exported `.mlmodelc` auditor (`pipeline.py::audit_exported_coreml_bundle`):** Parses `model.mil` ops, MILBlob v2 descriptors (`weights/weight.bin`), and `cpu_head.safetensors` directly in pure Python so `evaluate_exported_fitness` audits *actual exported weights & peak guards* rather than copying pre-export FP32 stats.
- **GPTQ CoreML export ([`export/parakeet_coreml.py`](../../export/parakeet_coreml.py), [`gptq.py`](gptq.py)):**
  - Calibrates with `ane_ln=ln_guard` (including `LnGuard.ALL` guarded FP16-eps LayerNorm) and threads `return_biases=True` (`bias_updates["joint.enc.bias"]`) directly into `build_encoder_model(..., override_biases=...)`.
  - Produces shared `encoder.mlmodelc` (`ct.EnumeratedShapes`, `T=32,112`) or separate buckets (`--buckets separate`) at `q8` / `q4` only.

## Constraints & Invariants
- **Zero silent fallbacks:**
  - `_load_luts_with_source` raises `FileNotFoundError` when M4 silicon LUT `.npz` files are missing unless `allow_analytical_fallback=True` is explicitly opted in.
  - `ste_q4_group32` / `ste_q4_kmeans` raise `ValueError` on `out_c % group_size != 0`.
  - `generate_distill_corpus` / `load_calibration_clips` / `cached_speech_wavs` / `_collect_h23_activations` fail loudly on missing corpora or manifests (no silent `say` synthesis).
  - `cholesky_hessian_inv_upper` emits `RuntimeWarning` + structured diagnostics on damping/eigh/diagonal fallback; `json_safe` raises `ValueError` on `NaN`/`Inf` metrics.
- **Hardware specs (`docs/ane-hardware.md`):** FastConformer depthwise conv is `9-tap` (`KERNEL = 9`); use `--guard-l0-only` flag when testing single-layer LN guard exports.
