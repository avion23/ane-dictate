# ANE Weight Analysis, GPTQ & Export Pipeline (`python/ane_weights/` & `export/`)

## What
Offline Python tooling (`uv run ane-weights`) and the CoreML exporter ([`export/cohere_coreml.py`](../../export/cohere_coreml.py)) that inspect, quantize (`q8`/`q4`), audit, and gate **Cohere Transcribe 2.0** (`2.0B` / `2.0-nano`) weights for Apple Neural Engine execution, alongside multilingual ASR evaluation suites (`eval/`).

## Why
Naive FP16/Q8/Q4 export triggers ANE fixed-point `±32,768` accumulator overflows, sticky-`Inf` normalization explosions, and `×127` INT8 pre-scale overflows on massive-activation layers.

## How
- **Cohere Transcribe 2.0 Gated Pipeline ([`cohere/pipeline.py`](cohere/pipeline.py), [`cohere/spec.py`](cohere/spec.py), [`cohere/healing.py`](cohere/healing.py), [`export/cohere_coreml.py`](../../export/cohere_coreml.py)):**
  - `ane-weights cohere-pipeline` drives an explicit introspectable FSM (`CoherePipelineFSM`) from immutable `model.stock.safetensors` through 5 mechanical promotion gates: stock verification, control-token vitality (norm floor + unused `<|spltoken*|>` centroid cosine `<= 0.50`), 3-tier ANE MAC-safe `FP16`/`Q8`/`W4_LUT` protection (`fp8_scales` + kurtosis + Marchenko–Pastur rank-1 spikes, zero-match guard), exact `cohere_cpu_head_v2` Matrix8 dead-tensor allowlist + `100%` ANE + Jetsam byte budget (`<= 1,280 MiB` `2.0B` / `<= 330 MiB` `Nano`), and optional paired `eval compare --gate` / `bench/latency.py --baseline` non-inferiority before atomic promotion.
- **Direct exported `.mlmodelc` auditor ([`mil_audit.py`](mil_audit.py)):** Parses `model.mil` ops and MILBlob v2 descriptors (`weights/weight.bin`) directly in pure Python (`index_milblob_v2`, `parse_mil_program`, `audit_coreml_bundle_mil`) to verify finiteness and offset integrity of exported bundles.
- **Pure-NumPy/SciPy $\Sigma_X$-GPTQ math & calibration clip loaders ([`gptq.py`](gptq.py)):** Provides `centered_covariance`, `gptq_bias_correction`, `gptq_quantize_matrix`, `weighted_kmeans_1d_fp16`, and `load_calibration_clips` consumed directly by `export/cohere_coreml.py` and `cohere/healing.py`.
- **Multilingual canonical ITN & word-aligned punctuation ([`asr_metrics.py`](asr_metrics.py)):**
  - Canonicalizes spoken vs. written numbers, compounds (`zweihundertfünfzig`, `vierentwintig`), clitics (`l'`, `qu'`, `'t`), clock times (`14:30 Uhr`, `16h30`), European decimal commas, currencies, and abbreviations across `en`, `de`, `fr`, `es`, `it`, `nl`, `de+en`, and `detect`, alongside word-aligned positional punctuation F1 (`.`, `,`, `?`, `!`, `question_f1_pct`).
- **Non-parametric statistical comparison, calibration & corpus auditing ([`statistics.py`](statistics.py), [`eval/compare.py`](eval/compare.py), [`corpus_audit.py`](corpus_audit.py), [`eval/health_gates.py`](eval/health_gates.py)):**
  - `ane-weights eval compare`: Utterance-clustered ratio-of-sums WER bootstrap (Percentile + Efron BCa 95% CIs + jackknife outlier diagnostics), exact meet-in-the-middle / Phipson-Smyth paired sign-flip test, NIST MAPSSWE Wilcoxon/sign, exact/mid-$p$ McNemar, paired mean & `p90` lag bootstrap, confidence calibration (`ECE`, `Brier`, `NLL`, `AURC`, Clopper-Pearson optimal `fast_confidence` $\tau^*$), BH-FDR/Holm multi-slice correction, TOST non-inferiority gate, and intra-utterance MDE sample-size calculator.
  - `ane-weights corpus-audit`: 3-layer split leakage audit (WAV SHA-256, canonical transcript, 4-gram Jaccard), language/punctuation/interrogative/digit stratification, and waveform health (`digital_clipping`, `dc_offset`, `unexpected_silence`, `non_finite`), plus 6-gate `eval health-gates` (`6_interrogative_question_recall`).

## Constraints & Invariants
- **Zero silent fallbacks:**
  - `load_calibration_clips` fails loudly on missing corpora or manifests unless `allow_tts_synthesis=True` is opted in.
  - `cholesky_hessian_inv_upper` emits `RuntimeWarning` + structured diagnostics on damping/eigh/diagonal fallback.
  - `audit_coreml_bundle_mil` raises `FileNotFoundError` / `ValueError` loudly on missing or non-finite CoreML artifacts.
