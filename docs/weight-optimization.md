# Weight-Optimization & Statistical Gating Pipeline (`ane_weights`)

This document records both the active model-agnostic weight-space repair & statistical gating stack ([`python/ane_weights/interp/`](../python/ane_weights/interp/), `ane-weights cohere-trace edit-weights`, `ane-weights eval compare --gate`) and the historical archive of the retired offline, stage-gated Parakeet TDT 0.6B v3 pipeline (`python/ane_weights/pipeline.py`, `ane-weights pipeline`, `T ∈ {32, 64, 112}`). **Cohere Transcribe 2.0 (`T ∈ {32, 112}`, `ane-weights cohere-pipeline`) is the sole active runtime pipeline**; Parakeet sections below are preserved as historical archive. For the M2/M4 fixed-point MAC accumulator (`±32,768` sticky-`Inf`) and activation LUT hardware model, see [`docs/ane-hardware.md`](ane-hardware.md); for the active Tier-1 Cohere Transcribe 2.0 ANE export pipeline and full `cohere-trace` CLI reference, see [`docs/cohere-transcribe-architecture.md`](cohere-transcribe-architecture.md).

---

## 1. Stage-Gated State Machine, Fitness & Rollback Rules

`run_finetune_pipeline` (historical `pipeline.py`) advances a single immutable accepted state `_Accepted(weights, fitness, ln_guard, alpha_l0)` through Stages 0–5. Each step constructs a candidate from the currently accepted checkpoint, evaluates it on a deterministic held-out bundle (`build_eval_bundle`), and either promotes it (`KEPT`) or discards it (`ROLLED_BACK`).

### Source Hygiene & Disjoint Data Splits

* **Immutable stock-source enforcement (`require_stock_source` & `resolve_stock_safetensors_path`):** Refuses modified or previously derived inputs (`DirtySourceError`) across `ane-weights pipeline`, `fix`, `distill-ane`, `cma-es`, and `export/parakeet_coreml.py`. Derived safetensors stamp `__metadata__.ane_weights_derived = "1"`, `ane_weights_stage`, and `source_sha256`, and `resolve_stock_safetensors_path` always selects `model.stock.safetensors` when present.
* **Disjoint splits:** `build_eval_bundle` holds `36` speech clips (`12` LibriSpeech + `24` `neural_tts_test`), `8` quiet speech copies (`-52 dBFS`), `46` non-speech clips (seed `4242`), and `0 dBFS` stress clips. Gauge estimation, breath-subspace collection, and CMA-ES calibration use disjoint `neural_tts_train`, even-indexed `calib_nonspeech_wide`, and separate trigger seeds (`42` / `123`).

### Scalar Composite Fitness & Gate Tolerances

Every `StageFitness` evaluation computes a non-negative loss and maps it to `(0, 100]` (`100 / (1 + composite_loss)`); bracketed terms are included only when measured (`None` otherwise, never zero-filled):

$$
\begin{aligned}
\text{composite\_loss} &= 1.0 \cdot \text{live\_norm\_wer\_pct} + 0.5 \cdot \text{batch\_norm\_wer\_pct} + 1.5 \cdot \text{quiet\_norm\_wer\_pct} \\
&\quad + 0.20 \cdot \max(0, 100 - \text{punct\_f1}) + 5.0 \cdot \text{nonspeech\_tokens} + 2.0 \cdot \text{filler\_words} \\
&\quad + 1000.0 \cdot \text{sticky\_inf\_count} + 0.35 \cdot \text{deletion\_rate\_pct} \\
&\quad \big[+ 0.75 \cdot \max(0, \text{mean\_lag\_s} - 0.24) + 2.0 \cdot \max(0, \text{mean\_lag\_s} - 0.65)\big] \; \big[+ 1.5 \cdot \max(0, \text{p90\_lag\_s} - 0.85)\big] \\
&\quad \big[+ 0.75 \cdot \text{multilingual\_norm\_wer\_pct}\big] \; \big[+ 0.50 \cdot \text{severe\_noise\_norm\_wer\_pct}\big] \; \big[+ 2.0 \cdot \max(0, \text{ece} - 0.05)\big]
\end{aligned}
$$

| Axis (`StageFitness` field) | Measured by | Purpose |
| :--- | :--- | :--- |
| `deletion_rate_pct` | MLX and `eval-stream` | Prevents blank-biased heads from buying silence with dropped words |
| `mean_lag_s` | `eval-stream` live pass | Penalizes commit latency above the 3-frame (`240 ms`) floor |
| `p90_lag_s` | `eval-stream` live pass | Bounds tail commit latency |
| `multilingual_norm_wer_pct` | Non-English bundle clips | Guards `de/fr/es/it/nl` accuracy |
| `severe_noise_norm_wer_pct` | `<= 0 dB` SNR sweep (`eval quality --snr-sweep`) | Guards `0` / `-5 dB` robustness |
| `ece` | `eval-stream` live `word_confs` | Prevents overconfident calibration drift |

**Normalizers & active statistical gating ([`asr_metrics.py`](../python/ane_weights/asr_metrics.py), [`eval/compare.py`](../python/ane_weights/eval/compare.py), [`statistics.py`](../python/ane_weights/statistics.py)):** `score_row` emits raw (`wer_pct`), canonical ITN (`norm_wer_pct`, English ITN on `en` only, diacritics preserved elsewhere), and OpenASR-normalized (`open_asr_wer_pct`, comparable to `arXiv:2509.14128v2` §6.1). Better/worse claims use `ane-weights eval quality --compare` or `ane-weights eval compare` (utterance-clustered paired bootstrap 95% BCa CI with exact tie handling + exact/sign-flip randomization test).

### Active Statistical Non-Inferiority Gate (`ane-weights eval compare --gate`)

While the legacy Parakeet `pipeline.py` module was retired once Cohere Transcribe 2.0 became the sole Tier-1 engine, every Cohere promotion gate in [`ane-weights cohere-pipeline`](../python/ane_weights/cohere/pipeline.py) and [`eval/compare.py`](../python/ane_weights/eval/compare.py) enforces these mechanical TOST non-inferiority tolerances (verified by [`tests/python/test_stats_eval_mil_eternal_laws.py`](../tests/python/test_stats_eval_mil_eternal_laws.py)):

| Gate Axis (`eval/compare.py`) | Default Tolerance | Enforcement Rule |
| :--- | :--- | :--- |
| Overall `norm_wer_pct` | `max_norm_wer_margin_pct = 0.50 pp` | Upper 95% BCa bound of $\Delta\text{Norm WER} \le +0.50\text{ pp}$ |
| Protected slices (`quiet_dropoff`, `noisy_snr12_dc`, `reverb_rt60_450ms`, `clause_pauses_breaths`, `severe_noise`, per-language non-`en`) | `0.50 pp` per slice | TOST non-inferiority on every present protected slice (`<= 0 dB` pooled as `severe_noise`) |
| Live commit latency (`mean_ms`, `p90_ms`) | `max_lag_margin_ms = 25.0 ms` (`p90`: `2×` = `50.0 ms`) | Paired bootstrap TOST on both mean and `p90` commit lag when live latency is present |
| Word-aligned punctuation (`aligned_punct_f1_pct`) | `max_punct_f1_margin_pct = 2.0 pp` | Lower 95% BCa bound $\ge -2.0\text{ pp}$ (higher is better) |
| Confidence calibration (`ECE`) | `max_ece_regression = 0.02` | $\Delta\text{ECE} \le +0.02$; fails if candidate drops calibration metrics present in baseline |
| Non-speech hallucinations | `0` words | `nonspeech_words_b == 0` and `<= nonspeech_words_a` |

### Active Tier-1 Weight-Space Repair (`python/ane_weights/interp/`, `ane-weights cohere-trace edit-weights`)

For **Cohere Transcribe 2.0 (`2.0B`)**, non-speech hallucination repair runs through the strictly leaf-only, model-agnostic [`python/ane_weights/interp/`](../python/ane_weights/interp/) package (zero imports from `ane_weights.cohere` or `ane_weights.pipeline`, enforced by [`test_coding_rules.py`](../tests/python/test_coding_rules.py)) via `CohereAsrAdapter` ([`cohere/adapter.py`](../python/ane_weights/cohere/adapter.py)) and `ane-weights cohere-trace` ([`cohere/trace_cli.py`](../python/ane_weights/cohere/trace_cli.py)):

* **Sequential exact-VJP nullspace/ridge solver ([`interp/solver.py`](../python/ane_weights/interp/solver.py)):** `solve_sequential_exact_vjp` computes exact per-clip logit-difference VJPs (`logit_diff_vjp`) and solves constrained layer-wise updates with first-class `sample_weights`, a Woodbury/dual fast exact-nullspace path, cached PSD speech covariance (`CovarianceSpec`, optionally augmented with `-18 dB` / `+5 dB` pink noise via `--augment-speech-cov` and `--trailing-silence`), symmetric deployed quantization simulation (`--sim-quant none|bf16|bf16_matrix8`), and full-transcript teacher-forced `mean_kl`/`max_kl` gating (`--max-speech-max-kl`).
* **End-to-end provenance ([`interp/checkpoint.py`](../python/ane_weights/interp/checkpoint.py), [`cohere/pipeline.py`](../python/ane_weights/cohere/pipeline.py)):** Immutable `model.stock.safetensors` -> `weight_edit_manifest.json` -> `cpu_head.safetensors` metadata -> `cohere_pipeline_report.json` -> `bundle_manifest.json`.
* **Freshly measured real-ANE `2.0B` repair (`L5, L6, L7 ffn.down_proj`, `lambda_preserve = 500`, `max_rel_frob = 0.08`):**
  * **`eval_quality_v1 --snr-sweep` (`N = 1,301`, paired bootstrap 95% CI):**
    * `coreml_q4` *(unified macOS & iOS shipped bundle, RTN `v2`)*: **`4.996% -> 4.996%`** norm & OpenASR WER (`6.46%` raw, `Δ = 0.0%`, `95% CI [0.0, 0.0]`, `115.2` RTFx, `1,275.6 / 1,280 MiB`).
    * `coreml_q4` *(GPTQ-W4 + `cohere_cpu_head_v3` `Q4_b64` decoder, 2026-12-17)*: **`4.38% -> 4.46%`** norm & OpenASR WER (`+0.08 pp`, `95% BCa CI [+0.00%, +0.42%]`, `66/67` exact ties, TOST **`PASS`**, `0` non-speech words, `ECE 0.0193 -> 0.0177`, `cpu_head 159.1 -> 96.8 MiB`); full 48L streamlined re-export (`--buckets 32,112 --multifunction --decoder-q4 --gptq-w4`, 28 disjoint FLEURS clips): **`4.30%`** norm & OpenASR WER (`5.76%` raw, `ECE 0.0164`, `0` non-speech words, `120.8×` RTFx, **`1,215.2 MiB`** dual-bucket).
    * `coreml_q8` *(retired historical ref.)*: **`4.304% -> 4.304%`** norm & OpenASR WER (`5.76%` raw, `Δ = 0.0%`, `95% CI [0.0, 0.0]`, `118.2` RTFx, `2,150.2 / 2,400 MiB`).
  * **`eval health-gates` (`coreml_q8`):** **`6/6 PASS`** (`RTF = 0.0132`, `100%` Q-recall, `2.70%` `+5 dB` cafe).
  * **14-language FLEURS (`28` clips, `N = 848`):** `19.69% -> 19.81%` norm WER (`0` dropped/substituted words).
  * **126-clip × 8-mode non-speech stress (`1,008` evals, real ANE `q8`):** **`72/1,008 -> 6/1,008` (`-91.7%`)**; held-out all 8 modes **`30/504 -> 3/504` (`-90.0%`)**; held-out clean modes **`12/315 -> 0/315` (`-100%`)**.

### Historical Parakeet Stage Gates (`pipeline.py`, retired)

All four historical Parakeet gates required `sticky_inf_count == 0` in `decide`:

| Gate | Stage | Fitness Tolerance | Max Loss Increase | Additional Invariants |
| :--- | :--- | :--- | :--- | :--- |
| `GATE_PRE_CANONICALIZE` | Stage 1 | `1e-6` | `inf` | — |
| `GATE_POST_DISTILL` | Stage 3 | `0.05` | `1.0` | No increase in `multilingual_norm_wer_pct` |
| `GATE_CALIBRATION` | Stage 4 | `strict` (`>`) | — | No increase in `nonspeech_tokens`, `quiet_norm_wer_pct`, `multilingual_norm_wer_pct`, or `severe_noise_norm_wer_pct` |
| `GATE_Q8_CLIP` | Stage 5 | `0.05` | `1.0` | — |

Fitness values compare only within the same evaluator (`mlx` vs. `eval-stream`); with `--eval-stream-bin`, Stage 0 records `_stock_on_device_baseline` (`stock_baseline / export_q8`) on `eval-stream` so Stage 5 exports compare like-for-like.

---

## 2. Stage-by-Stage ML, Algebraic & Numerical Techniques

* **Stages 1 & 3 — Algebraic Gauge Canonicalization (historical `gauges.py`, `transforms.py`):** `apply_algebraic_gauges` applies exact scale/shift transforms (`center_residual_nullspace`, `balance_conv_bn_gauge` holding `max_folded_dw_l1 <= 16.0`, plus attention/norm/joint gauges) that preserve the network function up to FP32 rounding. Because static residual scaling ($\alpha_l x_l$) has at most a `25.9 dB` dynamic-range budget before hitting `LN_EPS_FP16 = 2^-14` (`variance_limited_layers` `[1, 2, 23]`), the shipped pipeline retains `ln_guard = "all"` via `algebraic_gauges_only` and rolls back Stage 2 (`ane_ste_distill`, `ln_guard = "l0"`) in Stage 3.
* **Stage 2 — ANE-STE Distillation (historical `distill_ane.py`, [`acoustics.py`](../python/ane_weights/acoustics.py)):** Optional clean-teacher + streaming frontier distillation (`--live-frontier-stride`, M4 activation LUT STE, group-32 Q4 / per-row Q8 STE, `MuonHybridOptimizer`), kept available offline while the shipped Parakeet checkpoint uses Stage 0 + Stage 1 + Stage 4 + Stage 5.
* **Stage 4 — Breath-Subspace Projection & Bounded CMA-ES (historical `transforms.py`, `cma_es.py`):** Collects `h_23` states on speech (`99.20%` variance basis $V_s$) and non-speech triggers, projects `joint.enc.weight` right-orthogonal to the rank-2 non-speech complement $U_\perp$, and refines bounded head DOFs (`|log_s_enc|, |log_s_pred| <= 0.25`, `|d_blank| <= 0.15`) via $(\mu/\mu_w, \lambda)$-CMA-ES gated on disjoint fit/val sets and `GATE_CALIBRATION`.
* **Stage 5 — Q8 Clipping, 2-Pass Centroid-GPTQ Hybrid Q4 & 3-Bucket CoreML Export ([`gptq.py`](../python/ane_weights/gptq.py), historical `export/parakeet_coreml.py`):**
  1. `optimize_q8_row_clipping` clips only matrices where every row passes the `0.04` INT8 relative-L2 ceiling (reducing post-gauge `q8_outlier_matrices` from `21` to `19`, vs. `20` on the unclipped stock checkpoint in [`docs/ane-hardware.md`](ane-hardware.md)).
  2. Sequential $\Sigma_X$-GPTQ propagates quantized outputs layer-by-layer under `LnGuard.ALL`, updating biases via exact least-squares $\hat{b} = b + (W - \hat{W})\mu$ (`return_biases=True`).
  3. **Shipped default (`parakeet-coreml:q4`):** 2-Pass Alternating Centroid-GPTQ Hybrid Q4 (`--precision q4 --q4-policy hybrid --gptq`) keeps `L{0,1,2,22,23}`, `joint.enc`, and all attention/conv projections in Q8/FP16 while quantizing `L3..L21` `ff1/ff2` to group-32 4-bit LUTs (Pass 1 fits Hessian-weighted centroids; Pass 2 runs exact Cholesky OBC error propagation onto fixed centroids). Paired with Weight-Space Programmed Joint Head Calibration (`apply_hybrid_q4_gptq_head_gauge`, balancing `joint.pred` scale and `?` row/bias), this exports as a single weight-shared **3-bucket `encoder.mlmodelc`** (`T ∈ {32, 64, 112}`, `522.74 MB`, `2,126 / 2,126` `100%` ANE ops) plus validated `F16` `cpu_head.safetensors` (`43.61 MB`, `-50%` vs `F32`).

---

## 3. Vocabulary & Tokenization (`tokenizer.vocab` vs. `vocab.txt`)

`tokenizer.vocab` (historical `src/asr/parakeet/tdt_decoder.cpp`) holds `8,192` pieces (`0..273` special/control tokens + digits `'0'..'9'`, `274..8191` SentencePiece BPE pieces). In the `8,198`-row TDT joint output, `0..8191` index `tokenizer.vocab`, `8192` is `<blank>`, and `8193..8197` select duration skips `(0..4)`. `vocab.txt` is unused and never downloaded ([`download.mm`](../src/cli/download.mm)).

---

## 4. Runtime Hotword Shallow Fusion & Offline Vocabulary Learning

Domain terms and cased identifiers are boosted without touching encoder weights via historical `src/asr/parakeet/hotwords.{hpp,cpp}` and [`python/ane_weights/vocab_learn.py`](../python/ane_weights/vocab_learn.py):

* **Zero-allocation BPE trie (`HotwordTrie`):** Compiles user `vocab.{json,txt}` entries against `tokenizer.vocab` into a flat array-backed Aho-Corasick trie. `HotwordTrie::apply_logits` applies evidence-scaled boosts `min(b · (1 + 0.75 · depth), 6)` (`0.25 · b` on raw entry tokens, `0` on derived case-variant entries), traverses failure arcs so overlapping phrases continue cleanly, and gates boosts behind `logit[token] >= logit[<blank>] - 6` (root) or `- 8` (in-word).
* **Canonical replacements & live reload:** Case-insensitive `spoken -> replacement` rules normalize output forms (`~/.config/ane-dictate/vocab.{json,txt}`, reloaded live via `ane-dictate reload-vocab` / `RELOAD_VOCAB`).
* **Measured impact (`parakeet-coreml`, batch / live):** Raises domain jargon recall from `25.0%` (`4/16`) to **`81.25%` (`13/16`) batch** (`norm_wer 52.38% -> 19.05%`) and **`75.0%` (`12/16`) live** (`59.52% -> 30.95%`) with `0` silence insertions.

---

## 5. Final Measured Results & Audited Trade-offs

* **Shipped `parakeet-coreml:q4` (3-bucket Hybrid Q4 + WSP `F16` head):** On `ane-weights eval quality`, lowers batch WER from `2.17% / 1.55%` to **`1.86% / 1.24%`**, cuts live commit lag on `80 ms` ticks from `443 / 760 ms` to **`384 ms` mean / `620 ms` p90**, cuts M4 Max `long_en` latency to **`52.1 ms`**, achieves **`16/16` (`100%`)** spoken `?` recall, and eliminates non-speech insertions (`0`).
* **Rejected alternatives:** Static sink-channel clamping fails because `L0` and `L1..L2` (`depthwise_conv` transients `24–27 dB` above floor) spread energy broadly; `per_feature` std-floor clamping in `frontend.cpp` collapses quiet speech (`-70 dBFS`); ILME (`-λ log_softmax(joint(0, g_u))`) regresses all aggregate metrics; mixed `F16/F32` CPU heads degrade non-speech stability (`F16` `43.61 MB` matches `F32` bit-for-bit at half size).

---

## 6. Literature Foundations & Long-Form Audio (`arXiv:2509.14128v2`)

Parakeet TDT 0.6B v3 is trained on `~660k h` across 25 European languages plus `36k h` empty-target non-speech audio using a unified `8,192`-piece BPE vocabulary ([`arXiv:2509.14128v2`](https://arxiv.org/abs/2509.14128v2)). This repo mirrored its Table 6 SNR levels (`25 / 10 / 5 / 0 / -5 dB` in pink noise + `60 Hz` hum) and OpenASR multilingual normalizers in [`eval/quality.py`](../python/ane_weights/eval/quality.py) and [`eval/multilingual.py`](../python/ane_weights/eval/multilingual.py).

**Measured SNR sweep (`eval quality --snr-sweep`, `131` words/level, `norm_wer_pct`):**
- **Active Tier-1 Cohere 2.0B `v2` (`batch`, `--lang auto`, `0` non-speech insertions):**
  - `cohere-coreml:q4_v2` *(unified macOS & iOS shipped bundle, 2026-12-14 sweep)*: `0.00%` (`25 dB`), `1.53%` (`10 dB`), `0.76%` (`5 dB`), `5.34%` (`0 dB`), `35.88%` (`-5 dB`); severe (`<= 0 dB`) **`20.61%`** (`67`-clip overall raw `6.53%` / norm `5.07%` / OpenASR `5.07%`, `N = 1,301`, `RTFx = 112.4`; freshly measured post-repair `coreml_q4`: `4.996% -> 4.996%`, `6.46%` raw, `Δ = 0.0%`, `95% CI [0.0, 0.0]`, `115.2` RTFx).
  - `cohere-coreml:q8_v2` *(retired historical ref., 2026-12-14 sweep)*: `0.00%` (`25 dB`), `0.76%` (`10 dB`), `0.76%` (`5 dB`), `3.82%` (`0 dB`), `34.35%` (`-5 dB`); severe (`<= 0 dB`) **`19.08%`** (`67`-clip overall raw `5.76%` / norm `4.30%` / OpenASR `4.30%`, `N = 1,301`, `RTFx = 84.4`; freshly measured post-repair `coreml_q8`: `4.304% -> 4.304%`, `Δ = 0.0%`, `95% CI [0.0, 0.0]`, `118.2` RTFx).
- **Historical `parakeet-coreml:q4` (`batch / live`):** `0.00% / 0.00%` (`25 dB`), `0.76% / 3.05%` (`10 dB`), `3.05% / 7.63%` (`5 dB`), `12.21% / 22.14%` (`0 dB`), `63.36% / 71.76%` (`-5 dB`).

### 6.1 Long-Form Audio

Because active Cohere ANE buckets are fixed at `T ∈ {32, 112}` (`<= 8.96 s`; historically `T ∈ {32, 64, 112}` for Parakeet, avoiding the `T = 264` SRAM cliff in [`docs/ane-hardware.md`](ane-hardware.md#attention-map-sram-residency-t--112-vs-t--264)), [`Transcriber`](../src/asr/transcriber.cpp) and [`transcribe_long`](../src/asr/long_audio.cpp) cut audio at the quietest `100 ms` window near `8.8 s`. Only cuts landing inside speech (`>= 150 ms` non-silent) trigger a `1.0 s` overlap (`Transcriber::piece_overlap`). Overlapping seams merge via timestamp-anchored word LCS (`merge_overlap_words`, or carried predictor state in historical `ParakeetBackend::resume` + `join_resumed`).

**Controlled public-corpus verification ([`eval/corpus.py`](../python/ane_weights/eval/corpus.py), `parakeet-coreml:q4`, `1.0 s` overlap + predictor handoff vs. zero-overlap `v0.9.1`, `314–354×` RTFx):**

| Corpus (`ane-weights eval corpus`) | Clips (`RefW`) | `v0.9.1` OpenASR WER | Upgraded OpenASR WER (`[Wilson 95%]`) | Paired $\Delta\text{WER}$ (`95% CI`) |
| :--- | ---: | ---: | ---: | ---: |
| `librispeech-clean` (`test`) | `200` (`4,564`) | `2.43%` | **`1.93%`** `[1.57, 2.37]` | `-0.50 pp` `[-1.25, +0.09]` |
| `librispeech-other` (`test`) | `200` (`4,119`) | `4.93%` | **`4.05%`** `[3.49, 4.70]` | `-0.87 pp` `[-2.10, +0.03]` |
| `mls-fr` French (`test`) | `100` (`3,825`) | `10.93%` | **`7.63%`** `[6.83, 8.52]` | **`-3.29 pp`** `[-6.34, -0.59]` |
| `mls-es` Spanish (`test`) | `100` (`3,259`) | `3.84%` | **`2.24%`** `[1.79, 2.81]` | **`-1.60 pp`** `[-3.16, -0.22]` |
| `mls-de` German (`test`) | `100` (`2,677`) | `6.99%` | **`6.24%`** `[5.38, 7.22]` | `-0.75 pp` `[-2.36, +0.23]` |

Non-significant differences on `mls-nl` (`14.92% -> 14.98%`, `+0.06 pp`) and `mls-it` (`12.31% -> 12.80%`, `+0.49 pp`, `95% CI [-0.35, +1.58]`).
