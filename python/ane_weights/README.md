# ANE Weight Analysis, GPTQ & Export Pipeline (`python/ane_weights/` & `export/`)

## What
Offline Python tooling (`uv run ane-weights`) and CoreML exporters ([`export/cohere_coreml.py`](../../export/cohere_coreml.py), [`export/parakeet_coreml.py`](../../export/parakeet_coreml.py)) that inspect, gauge-canonicalize, sensitivity-profile, quantize (`q8`/`q4`), and gate **Cohere Transcribe 2.0** (`2.0B` / `2.0-nano`) and **Parakeet TDT 0.6B v3** weights for Apple Neural Engine execution.

## Why
Naive FP16/Q8/Q4 export triggers ANE fixed-point `±32,768` accumulator overflows, sticky-`Inf` LayerNorm explosions, and BatchNorm-folded depthwise conv activation amplification (`~200×` SiLU/sigmoid distortion).

## How
- **Cohere Transcribe 2.0 Gated Pipeline ([`cohere/pipeline.py`](cohere/pipeline.py), [`cohere/spec.py`](cohere/spec.py), [`export/cohere_coreml.py`](../../export/cohere_coreml.py)):**
  - `ane-weights cohere-pipeline` drives an explicit introspectable FSM (`CoherePipelineFSM`) from immutable `model.stock.safetensors` through 5 mechanical promotion gates: stock verification, control-token vitality (norm floor + unused `<|spltoken*|>` centroid cosine `<= 0.50`), 3-tier ANE MAC-safe `FP16`/`Q8`/`W4_LUT` protection (`fp8_scales` + kurtosis + Marchenko–Pastur rank-1 spikes, zero-match guard), exact `cohere_cpu_head_v2` Matrix8 dead-tensor allowlist + `100%` ANE + Jetsam byte budget (`<= 1,280 MiB` `2.0B` / `<= 330 MiB` `Nano`), and optional paired `eval compare --gate` / `bench/latency.py --baseline` non-inferiority before atomic promotion.
- **Parakeet Stage 0–5 Pipeline ([`pipeline.py`](pipeline.py)):**
  - **Published shipped bundle truth:** Uses **Stage 0 + Stage 1 (`algebraic_gauges_only`) + Stage 4 (`suppress_breath_subspace` + CMA-ES head refinement) + Stage 5 (`optimize_q8_row_clipping`)**. Stage 2 (`ane_ste_distill`) was **cleanly rolled back in Stage 3** in both code and `pipeline_report.json` (`ln_guard="all"` conflict).
  - `PipelineConfig` exposes all evaluation/optimization caps explicitly (`max_human`, `max_tts`, `max_quiet`, `max_nonspeech`, `audit_speech_clips`, `cma_clips`, `cma_max_evals`) with zero hidden magic literals.
- **Direct exported `.mlmodelc` auditor (`pipeline.py::audit_exported_coreml_bundle`):** Parses `model.mil` ops, MILBlob v2 descriptors (`weights/weight.bin`), and `cpu_head.safetensors` directly in pure Python so `evaluate_exported_fitness` audits *actual exported weights & peak guards* rather than copying pre-export FP32 stats.
- **GPTQ CoreML export ([`export/parakeet_coreml.py`](../../export/parakeet_coreml.py), [`gptq.py`](gptq.py)):**
  - Calibrates with `ane_ln=ln_guard` (including `LnGuard.ALL` guarded FP16-eps LayerNorm) and threads `return_biases=True` (`bias_updates["joint.enc.bias"]`) directly into `build_encoder_model(..., override_biases=...)`.
  - Produces shared `encoder.mlmodelc` (`ct.EnumeratedShapes`, `T=32,64,112`) or separate buckets (`--buckets separate`) at `q8` / `q4` only.
- **Multilingual canonical ITN & word-aligned punctuation ([`asr_metrics.py`](asr_metrics.py)):**
  - Canonicalizes spoken vs. written numbers, compounds (`zweihundertfünfzig`, `vierentwintig`), clitics (`l'`, `qu'`, `'t`), clock times (`14:30 Uhr`, `16h30`), European decimal commas, currencies, and abbreviations across `en`, `de`, `fr`, `es`, `it`, `nl`, `de+en`, and `detect`, alongside word-aligned positional punctuation F1 (`.`, `,`, `?`, `!`, `question_f1_pct`).
- **Non-parametric statistical comparison, calibration & corpus auditing ([`statistics.py`](statistics.py), [`eval/compare.py`](eval/compare.py), [`corpus_audit.py`](corpus_audit.py)):**
  - `ane-weights eval compare`: Utterance-clustered ratio-of-sums WER bootstrap (Percentile + Efron BCa 95% CIs + jackknife outlier diagnostics), exact meet-in-the-middle / Phipson-Smyth paired sign-flip test, NIST MAPSSWE Wilcoxon/sign, exact/mid-$p$ McNemar, paired mean & `p90` lag bootstrap, confidence calibration (`ECE`, `Brier`, `NLL`, `AURC`, Clopper-Pearson optimal `fast_confidence` $\tau^*$), BH-FDR/Holm multi-slice correction, TOST non-inferiority gate, and intra-utterance MDE sample-size calculator.
  - `ane-weights corpus-audit`: 3-layer split leakage audit (WAV SHA-256, canonical transcript, 4-gram Jaccard), language/punctuation/interrogative/digit stratification, and waveform health (`digital_clipping`, `dc_offset`, `unexpected_silence`, `non_finite`), plus 6-gate `eval health-gates` (`6_interrogative_question_recall`).
- **Clean-teacher, TDT lattice & bounded-lookahead distillation ([`acoustics.py`](acoustics.py), [`tdt_loss.py`](tdt_loss.py), [`distill_ane.py`](distill_ane.py)):**
  - Pairs noisy multi-condition + MEMS-mic crops (`apply_condition_pair`, `apply_mems_mic_profile`) and C++-exact truncated streaming prefixes (`conditioned_live_window` / `live_frontier_condition_pair`) against full-context clean teacher targets, with exact differentiable TDT forward-backward lattice loss (`--tdt-lattice-weight`), stochastic bounded right-context masking (`--right-context-frames`, `--causal-step-prob`), `LnGuard.ALL`-from-step-0 ANE-QAT, parameter-scoped freezing (`--train-scope`), and MDE benchmark quota planning (`ane-weights corpus-audit --plan-mde-pp 0.50`).

## Constraints & Invariants
- **Zero silent fallbacks:**
  - `_load_luts_with_source` raises `FileNotFoundError` when M4 silicon LUT `.npz` files are missing unless `allow_analytical_fallback=True` is explicitly opted in.
  - `ste_q4_group32` / `ste_q4_kmeans` raise `ValueError` on `out_c % group_size != 0`.
  - `generate_distill_corpus` / `load_calibration_clips` / `cached_speech_wavs` / `_collect_h23_activations` fail loudly on missing corpora or manifests (no silent `say` synthesis).
  - `cholesky_hessian_inv_upper` emits `RuntimeWarning` + structured diagnostics on damping/eigh/diagonal fallback; `json_safe` raises `ValueError` on `NaN`/`Inf` metrics.
- **Hardware specs (`docs/ane-hardware.md`):** FastConformer depthwise conv is `9-tap` (`KERNEL = 9`); use `--guard-l0-only` flag when testing single-layer LN guard exports.
