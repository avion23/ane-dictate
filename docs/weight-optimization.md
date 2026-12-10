# Parakeet TDT Weight-Optimization Pipeline (`ane_weights`)

This document specifies the offline, stage-gated weight-optimization and quantization pipeline in [`python/ane_weights/pipeline.py`](../python/ane_weights/pipeline.py) (`ane-weights pipeline`) that converts a stock Parakeet TDT 0.6B v3 checkpoint into ANE-calibrated checkpoints and dual CoreML (`q8` / `q4`) bundles. For the underlying M2/M4 fixed-point MAC accumulator (`±32,768` sticky-`Inf`), Q8 pre-scale arithmetic, and activation LUT hardware model, see [`docs/ane-hardware.md`](ane-hardware.md).

---

## 1. Stage-Gated State Machine, Fitness & Rollback Rules

`run_finetune_pipeline` ([`pipeline.py`](../python/ane_weights/pipeline.py)) advances a single immutable accepted state `_Accepted(weights, fitness, ln_guard, alpha_l0)` through Stages 0–5. Each step constructs a candidate from the currently accepted checkpoint, evaluates it on a deterministic held-out bundle (`build_eval_bundle`), and either promotes it (`KEPT`) or discards it (`ROLLED_BACK`).

### Source Hygiene & Disjoint Data Splits

* **Immutable stock-source enforcement (`require_stock_source` & `resolve_stock_safetensors_path`):** Unconditionally refuses modified or previously derived inputs (`DirtySourceError`, `--allow-dirty-src` removed) across `ane-weights pipeline`, `fix`, `distill-ane`, `cma-es`, and `export/parakeet_coreml.py`. Every derived safetensors stamps `__metadata__.ane_weights_derived = "1"`, `ane_weights_stage`, and `source_sha256`, and `resolve_stock_safetensors_path` always selects `model.stock.safetensors` when present. For the `CohereLabs/cohere-transcribe-2.0` (`2.0B` / `2.0-nano`) W4-body + FP16/Q8-head healing architecture, see [`docs/cohere-transcribe-architecture.md`](cohere-transcribe-architecture.md).
* **Evaluation bundle (`build_eval_bundle`):** `36` speech clips (`12` `librispeech_human` + `24` `neural_tts_test` Kokoro-82M), `8` quiet speech copies (`-52 dBFS`), `46` non-speech clips (empty-reference `neural_tts_test` + odd-indexed `calib_nonspeech_wide` + acoustic trigger bank in `0.80 s` cold windows, seed `4242`), and `stress` clips (`0 dBFS` speech/impulse).
* **Disjoint gauge/calibration splits:** Residual statistics (`build_gauge_clips`), breath-subspace collection (`cached_speech_wavs`), and CMA-ES calibration (`real_pipeline_ops`) use `neural_tts_train`, even-indexed `calib_nonspeech_wide`, and separate trigger seeds (`42` / `123`).

### Scalar Composite Fitness & Gate Tolerances

Every `StageFitness` evaluation computes a non-negative loss and maps it to `(0, 100]` (`100 / (1 + composite_loss)`); bracketed terms exist only when the evaluation measured that axis (`None` otherwise, never zero-filled):

$$
\begin{aligned}
\text{composite\_loss} &= 1.0 \cdot \text{live\_norm\_wer\_pct} + 0.5 \cdot \text{batch\_norm\_wer\_pct} + 1.5 \cdot \text{quiet\_norm\_wer\_pct} \\
&\quad + 0.20 \cdot \max(0, 100 - \text{punct\_f1}) + 5.0 \cdot \text{nonspeech\_tokens} + 2.0 \cdot \text{filler\_words} \\
&\quad + 1000.0 \cdot \text{sticky\_inf\_count} + 0.35 \cdot \text{deletion\_rate\_pct} \\
&\quad \big[+ 0.75 \cdot \max(0, \text{mean\_lag\_s} - 0.24) + 2.0 \cdot \max(0, \text{mean\_lag\_s} - 0.65)\big] \; \big[+ 1.5 \cdot \max(0, \text{p90\_lag\_s} - 0.85)\big] \\
&\quad \big[+ 0.75 \cdot \text{multilingual\_norm\_wer\_pct}\big] \; \big[+ 0.50 \cdot \text{severe\_noise\_norm\_wer\_pct}\big] \; \big[+ 2.0 \cdot \max(0, \text{ece} - 0.05)\big]
\end{aligned}
$$

| Axis (`StageFitness` field) | Weight (`pipeline.py` constant) | Measured by | Blind spot it closes |
| :--- | :--- | :--- | :--- |
| `deletion_rate_pct` | `LOSS_W_DELETION_RATE = 0.35` | MLX and `eval-stream` (`score_bundle_transcripts`: deleted share of the speech + quiet reference words) | A blank-biased head that buys silence with dropped words |
| `mean_lag_s` | `LOSS_W_LAG_SLOPE = 0.75` above `LAG_PERCEPTUAL_FLOOR_S = 0.24`, plus `LOSS_W_LAG = 2.0` above `LAG_BUDGET_S = 0.65` | `eval-stream` live pass | The former zero-gradient zone below `650 ms` |
| `p90_lag_s` | `LOSS_W_P90_LAG = 1.5` above `LAG_P90_BUDGET_S = 0.85` | `eval-stream` live pass (nearest-rank 90th percentile of the word lags) | A tail that degrades while the mean holds |
| `multilingual_norm_wer_pct` | `LOSS_W_MULTILINGUAL_WER = 0.75` | Either backend, over bundle clips whose `EvalClip.language` is not English (`build_eval_bundle` holds none today, so the pipeline's own rows carry `None`) | English gains paid for in `de/fr/es/it/nl` |
| `severe_noise_norm_wer_pct` | `LOSS_W_SEVERE_NOISE_WER = 0.50` | Callers that score a `<= 0 dB` SNR set (`ane-weights eval quality --snr-sweep` reports it; the pipeline evaluators leave `None`) | Clean-speech gains paid for at the `0` and `-5 dB` end of `arXiv:2509.14128v2` Table 6 |
| `ece` | `LOSS_W_ECE = 2.0` above `ECE_BUDGET = 0.05` | `eval-stream` live pass when every row carries `word_confs` | Miscalibrated word confidences (tap-to-repair, `is_hesitation` thresholds) |
| `padding_waste_pct` | none (telemetry in `to_dict()`) | `eval-stream` rows that report `valid_frames` / `bucket_frames` | — |

`mean_lag_s`, `p90_lag_s`, `ece` and `padding_waste_pct` are `None` in MLX evaluation, where `live_norm_wer_pct` repeats `batch_norm_wer_pct`. `StageFitness.__post_init__` rejects non-finite or negative values, an `ece` outside `[0, 1]` and a `padding_waste_pct` outside `[0, 100]`; `to_dict()` records `speech_ref_words` / `quiet_ref_words` with their `one_word_quantum_pct` (`100 / N`).

**Why the scalar needed more axes (Goodhart blind spots of the former formula):**

* **The `[0, 650 ms]` lag dead zone.** The former lag term was `2.0 * max(0, mean_lag_s - 0.65)`: every commit lag below `650 ms` cost exactly `0.0`. In the same-backend table below the pipeline moved `parakeet-coreml:q8` from `0.456 s` (stock) to `0.519 s` (published), a `+63 ms` drift the fitness could not see, and a regression of the shipped `384 ms` to `649 ms` (`+265 ms`) would have been free as well. The term is now continuous with two slopes: zero up to `240 ms` (three `80 ms` FastConformer frames; a commit cannot be earlier than the frames that carry the word), `0.75` per second from there and `2.75` per second above the `650 ms` budget. The `+63 ms` drift costs `0.047` loss units and `384 -> 649 ms` costs `0.199` (`test_fitness_formula_is_the_documented_one`, `test_lag_loss_is_continuous_and_monotone_with_a_tail_knee`).
* **Deletion asymmetry.** One hallucinated non-speech token costs `5.0`; one deleted word of the bundle's `646` speech reference words costs `100 / 646 = 0.155` through the live WER. A head search can therefore pay for one token of silence with up to `32` dropped words, and raising `<blank>` is the cheapest way to do it. `deletion_rate_pct` (over the `646 + 143 = 789` speech and quiet words) charges a deletion `0.044` on top of its WER cost, `29 %` more than a substitution, without touching insertions; `calibration.CalibScore.selection_loss` applies the same asymmetry inside the head search, and `CalibScore.to_dict()` now reports `deletion_rate_pct`. Hypotheses are never stripped of fillers before scoring (`asr_metrics.count_leaked_fillers`), so emitting hesitations cannot lower a WER either.
* **Small denominators.** The quiet set has `143` reference words: one word is `0.70 %` of quiet WER and `1.05` loss units, which is the whole gap between quiet `1.40 %` and `2.10 %` in the tables below. A language set of `16` words moves `6.25 %` per word, and its 95 % Wilson interval at one error is `[1.1 %, 28.3 %]` (`asr_metrics.wilson_interval_pct`). A difference below the one-word quantum of its denominator (`asr_metrics.min_detectable_wer_delta_pct`) is not a measurement, and a difference between two runs counts as real only when the paired utterance-level bootstrap interval of `asr_metrics.paired_wer_bootstrap` excludes zero (`ane-weights eval quality --compare BASELINE.json`: pooled delta, 95 % percentile interval over `2,000` resamples of the utterances, exact two-sided binomial sign test of wins against losses).
* **Calibration and off-distribution guards.** `ece` above `0.05` costs `2.0` per unit, so a head edit that lowers WER by saturating confidences pays for it. `GATE_CALIBRATION` additionally rolls a candidate back when both it and the accepted checkpoint measured `multilingual_norm_wer_pct` or `severe_noise_norm_wer_pct` and the candidate's is higher, whatever its fitness.

**Normalizers behind the WER terms ([`asr_metrics.py`](../python/ane_weights/asr_metrics.py)).** `normalize_asr_words(text, language=...)` applies the English ITN rules (titles, contractions, UK/US spellings, spoken numbers) to English only; any other language is NFC-composed, lower-cased and stripped of punctuation with its diacritics and word-internal apostrophes kept, so `prüft -> pruft` is a word error. `normalize_open_asr_words` is the second, leaderboard-comparable form of `arXiv:2509.14128v2` §6.1 (English normalizer for English; for other languages `ß -> ss`, `œ -> oe`, `æ -> ae`, `ø -> o`, `ł -> l`, `đ -> d`, `ı -> i`, NFKD with combining marks dropped, symbols and punctuation to spaces). `score_row` emits raw (`wer_pct`), canonical (`norm_wer_pct`) and leaderboard (`open_asr_wer_pct`) counts side by side; the fitness uses the canonical one.

**Worked example (measured 2026-12-08, `parakeet-coreml:q4`, the `34`-clip suite, `32` clips with a reference and `646` words).** `ane-weights eval quality --compare` of the v0.9.1 runtime and bundle against a report saved on 2026-12-04 from an earlier `coreml_q4` bundle:

| Mode | Normalized WER (baseline -> this run) | Delta, 95 % bootstrap interval | Wins / losses / ties | Sign test $p$ | Interval excludes `0` |
| :--- | ---: | ---: | ---: | ---: | :--- |
| batch | `1.86 % -> 1.24 %` | `-0.62 [-1.38, +0.00]` | `2 / 0 / 30` | `0.500` | no |
| live | `1.55 % -> 3.41 %` | `+1.86 [+0.17, +4.34]` | `2 / 8 / 22` | `0.109` | yes |

The batch gain is four words on two clips: real as a count, not distinguishable from zero on this suite. The live loss is spread over eight clips and its interval excludes zero, although the sign test alone (ten decided clips) would not reject. The live figure of this run (`4.33 %` raw, `3.41 %` normalized, lag `382 / 620 ms`) is also above the `3.10 % / 2.32 %` quoted for the same configuration in §5 and the README, while its batch WER (`1.86 % / 1.24 %`) and lag reproduce them; the cause has not been investigated here.

**Recorded tables predate these terms.** The two tables below were recorded with the v0.9.1 formula (lag term `2.0 * max(0, mean_lag_s - 0.65)` only) and are reproduced as recorded; they have not been re-measured. Applying the new lag terms to the recorded mean lags (derived, not measured) adds `0.156` to `0.213` loss units to the same-backend rows (`0.448 s` to `0.524 s`) and raises the lag cost of the two Stage 5 export rows from `0.378` / `0.276` to `0.827` / `0.687`. Deletion rates, 90th-percentile lags and calibration errors were not stored with those runs, so their losses under the current formula are unknown until the pipeline is run again.

Fitness values are only compared within the same backend (`mlx` vs. `eval-stream`): the MLX evaluation decodes every clip without `LiveStream`'s voice-activity gate and without `is_hesitation`, so the non-speech tokens and filler words that dominate its loss (`57` and `20` on the stock checkpoint) have no counterpart in an `eval-stream` score. With `--eval-stream-bin`, Stage 0 therefore records a second `BASELINE` row, `stock_baseline / export_q8` (`_stock_on_device_baseline`): the source exported with the Stage 5 flags and scored by the same `eval-stream` run, the only row the Stage 5 exports may be compared with. `format_summary_table` prints those scores on their own line (`on_device_fitness`).

| Gate | Stage | Fitness Tolerance | Max Loss Increase | Hard Invariants (`decide`) |
| :--- | :--- | :--- | :--- | :--- |
| `GATE_PRE_CANONICALIZE` | Stage 1 | `1e-6` | `inf` | `sticky_inf_count == 0` |
| `GATE_POST_DISTILL` | Stage 3 | `0.05` | `1.0` | `sticky_inf_count == 0` (both fitness and loss bounds must hold) |
| `GATE_CALIBRATION` | Stage 4 | `strict` (`>`) | — | `sticky_inf_count == 0`, no `nonspeech_tokens` increase, no `quiet_norm_wer_pct` increase, no `multilingual_norm_wer_pct` / `severe_noise_norm_wer_pct` increase when both sides measured it |
| `GATE_Q8_CLIP` | Stage 5 | `0.05` | `1.0` | `sticky_inf_count == 0` |

* **Why both fitness and loss bounds are enforced on lossy steps:** Since $\Delta \text{fitness} = -100\,\Delta \text{loss} / (1 + \text{loss})^2$, a `0.05`-point fitness tolerance permits `0.02` loss units at loss `5` but `~56` loss units (`11` hallucinated non-speech tokens) at the stock baseline loss of `334.59`. Capping `max_loss_increase = 1.0` (`LOSSY_STEP_MAX_LOSS_INCREASE`) limits lossy regression to at most `1` point of live WER regardless of baseline loss.
* **Two-part ANE accumulator verification (`ane_accumulator_health`):** Runs exact M2 fixed-point arithmetic ([`audit_ane.py`](../python/ane_weights/audit_ane.py)) across stress and audit speech clips (LayerNorms, FP16-promoted/Q8 `1×1` convs, prescaled depthwise convs, MHA matmuls), and—whenever any layer lacks the peak guard (`ln_guard != "all"`)—forwards every clip in `EvalBundle` to count clips whose unguarded LayerNorm input reaches `ANE_M2_ACC_LIMIT = 32,768.0`.

### Measured Run Progression (`pipeline_report.json`)

Recorded on `model.stock.safetensors` (`epochs=2`, `lr=2e-5`, `batch_size=4`, `num_clips=48`, `distill_precision="q8"`, `optimizer="muon"`, `min_alpha_l0=0.05`, `max_abs_blank=0.15`, `cma_clips=24`, `cma_max_evals=600`):

| # | Stage / Step | Decision | Backend | LN Guard | Fitness | Loss | Live / Batch / Quiet WER% | Nonspeech / Filler | Sticky Inf | Max LN $\sum x^2$ | Max DW $L_1$ | Q8 Outliers |
|---:|---|---|---|---|---:|---:|---|---:|---:|---:|---:|---:|
| 0 | `stock_baseline` / `measure` | `BASELINE` | `mlx` | `all` | `0.2980` | `334.594` | `2.01 / 2.01 / 2.10` | `57 / 20` | `0` | `1,515` | `903.47` | `20` |
| 1 | `algebraic_pre_canonicalize` / `gauges_and_residual_scale` | `ROLLED_BACK` | `mlx` | `l0` | `0.0052` | `19,333.545` | `2.01 / 2.01 / 1.40` | `57 / 20` | **`19`** | `102,130` | `16.00` | `21` |
| 1 | `algebraic_pre_canonicalize` / `algebraic_gauges_only` | `KEPT` | `mlx` | `all` | `0.2980` | `334.594` | `2.01 / 2.01 / 2.10` | `57 / 20` | `0` | `1,515` | `16.00` | `21` |
| 2 | `ane_ste_distill` / `distill_as_trained` | `MEASURED` | `mlx` | `l0` | `0.0299` | `3,338.362` | `1.86 / 1.86 / 2.10` | `59 / 17` | `3` | `50,466` | `16.01` | `21` |
| 3 | `post_distill_recanonicalize` / `gauges_and_residual_scale` | `ROLLED_BACK` | `mlx` | `l0` | `0.0299` | `3,338.362` | `1.86 / 1.86 / 2.10` | `59 / 17` | **`3`** | `50,466` | `16.00` | `21` |
| 3 | `post_distill_recanonicalize` / `all_layer_guard` | `ROLLED_BACK` | `mlx` | `all` | `0.2947` | `338.362` | `1.86 / 1.86 / 2.10` | `59 / 17` | `0` | `1,352` | `16.00` | `21` |
| 4 | `disfluency_and_head_calibration` / `suppress_breath_subspace` | `KEPT` | `mlx` | `all` | `0.3139` | `317.594` | `2.01 / 2.01 / 2.10` | `54 / 19` | `0` | `1,515` | `16.00` | `21` |
| 4 | `disfluency_and_head_calibration` / `cma_es_head_refinement` | `KEPT` | `mlx` | `all` | `0.4331` | `229.878` | `2.17 / 2.17 / 1.40` | `37 / 18` | `0` | `1,515` | `16.00` | `21` |
| 5 | `quantize_and_export_coreml` / `optimize_q8_row_clipping` | `KEPT` | `mlx` | `all` | `0.4331` | `229.878` | `2.17 / 2.17 / 1.40` | `37 / 18` | `0` | `1,515` | `16.00` | `19` |
| 5 | `quantize_and_export_coreml` / `export_q8` | `MEASURED` | `eval-stream` | `all` | **`7.3799`** | `12.550` | `2.94 / 2.17 / 2.10` | **`0 / 0`** | `0` | `1,515` | `16.00` | `19` |
| 5 | `quantize_and_export_coreml` / `export_q4` | `MEASURED` | `eval-stream` | `all` | **`7.5228`** | `12.293` | `2.79 / 2.17 / 2.10` | **`0 / 0`** | `0` | `1,515` | `16.00` | `19` |

*(Stages 0–5a measure MLX greedy decoding without C++ `LiveStream` VAD or `is_hesitation`; Stage 5 exports measure end-to-end `parakeet-coreml` execution via `eval-stream`, with `punct_f1 = 75.0%`, `mean_lag_s = 0.839 s` on `q8`, and `0.788 s` on `q4`.)*

#### Same-Backend Comparison (`eval-stream`, the Bundle's `90` Clips)

The recorded run above predates Stage 0's on-device row, so its `0.2980` (MLX) and `7.38` (`eval-stream`) are on different scales. Measured afterwards with one `eval-stream` build (2026-12-05), stock against the published checkpoint on each backend; the first row is `_stock_on_device_baseline` itself (the source exported with `--fast-ane --gptq`, `1,733 / 1,733` ANE ops, `857 s`):

| Backend | Weights | Fitness | Loss | Live / Batch / Quiet WER% | Non-speech words (live / batch) | Fillers (live) | Mean lag |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `parakeet-coreml:q8` | stock (Stage 0 `export_q8`) | `2.493` | `39.110` | `3.72 / 2.17 / 3.50` | `4` / – | `2` | `0.456 s` |
| `parakeet-coreml:q8` | published | **`8.044`** | `11.432` | `3.25 / 2.17 / 1.40` | `0 / 8` | `0` | `0.519 s` |
| `parakeet-coreml:q4` | published | `6.810` | `13.685` | `3.41 / 2.17 / 2.80` | `0 / 5` | `0` | `0.475 s` |
| `parakeet-ane:q8` | stock | `2.109` | `46.42` | `4.03 / 2.17 / 3.50` | `5 / 5` | `3` | `0.457 s` |
| `parakeet-ane:q8` | published | `3.777` | `25.47` | `2.94 / 2.17 / 1.40` | `2 / 6` | `2` | `0.524 s` |
| `parakeet-mlx:q8` | stock | `2.495` | `39.08` | `3.41 / 2.01 / 3.50` | `4 / 5` | `3` | `0.448 s` |
| `parakeet-mlx:q8` | published | `9.320` | `9.73` | `3.10 / 2.01 / 1.40` | `0 / 6` | `0` | `0.520 s` |

The stock checkpoint scores `2.1` to `2.5` on-device, not `0.30`: the pipeline's on-device gain is `2.49 -> 8.04` on `parakeet-coreml:q8` (non-speech words `4 -> 0`, fillers `2 -> 0`, quiet WER `3.50% -> 1.40%`), a factor of `3.2`, not `25`. One non-speech word costs `5` loss units, so a fitness near `8` falls to `3.8` on two words (`parakeet-ane`); `eval-stream` is deterministic (a repeated run reproduces `8.0436`). `q4` does not beat `q8` here: both have `0` live non-speech words and fillers, and `q4` loses on quiet WER (`2.80%` against `1.40%`) and one live word. In the recorded run `q4`'s `7.52` against `7.38` came from one live word (`2.79%` against `2.94%`) and `51 ms` less commit lag, not from fewer false triggers.

---

## 2. Stage-by-Stage ML, Algebraic & Numerical Techniques

### Stages 1 & 3: Exact Algebraic Gauge Canonicalization & Weight Health ([`gauges.py`](../python/ane_weights/gauges.py), [`transforms.py`](../python/ane_weights/transforms.py), [`geometry.py`](../python/ane_weights/geometry.py))

All exact gauges in `apply_algebraic_gauges` (`ALGEBRAIC_GAUGE_ORDER`) and `recanonicalize_and_regauge` (`REGAUGE_ORDER`) preserve the network function in real arithmetic up to FP32 rounding and are ordered strictly by tensor dependencies:

1. **`center_residual_nullspace`:** Because $\text{LayerNorm}(x + c \cdot \mathbf{1}) = \text{LayerNorm}(x)$ and every FastConformer block ends at `norm_out`, projecting out the channel-axis (`axis=0`) mean across `encoder.pre_encode.out.{weight,bias}`, all `24` layers' four residual branch projections (`feed_forward1.linear2`, `self_attn.linear_out`, `conv.pointwise_conv2`, `feed_forward2.linear2`), and `layers.{0..22}.norm_out.bias` removes unused constant offsets (`rel_l2_weight_delta = 0.0102` over `123` tensors). For layer `23`, the mean $\bar{\beta}$ of `norm_out.bias` is absorbed into `joint.enc.bias += joint.enc.weight @ (β̄ · 1)`.
2. **`balance_conv_bn_gauge` (Conformer GLU + Depthwise Kernel):** In the Conformer conv module's GLU $g = a \odot \sigma(b)$, the value half $a = W_{\text{pw1},:D} h + b_{\text{pw1},:D}$ feeds the depthwise convolution linearly. For every channel whose BatchNorm-folded depthwise $L_1$ norm exceeds `DW_CONV_TARGET_L1 = 16.0` (`128.0 * 0.125`), `balance_conv_bn_gauge` multiplies $(W_{\text{pw1}}[c], b_{\text{pw1}}[c])$ by $s_c > 1$ and divides $W_{\text{dw}}[c]$ by $s_c$, using bisection (`_safe_pw1_channel_scale`) so `pw1` stays within `0.5 * FP16_MAX` and per-row INT8 error $\le 0.04$. This reduces `max_folded_dw_l1` from `903.47` to `16.00` (`10` tensors changed) while leaving BatchNorm parameters untouched; `fold_conformer_bn` ([`policy.py`](../python/ane_weights/policy.py)) folds BatchNorm ($\gamma / \sqrt{\sigma^2 + 10^{-5}}$) at audit/distill/export time (with `DW_CONV_PRESCALE = 0.125` for any remaining channels $> 128.0$). *(Note: FastConformer's two Macaron FFNs use SiLU, which is not homogeneous, so they have no internal up/down diagonal gauge; `LINEAR2_PRE_SCALE = 0.5` is folded into `linear2` at load/export/GPTQ time.)*
3. **`balance_residual_stream_gauge` (conditional, `REGAUGE_ORDER` only):** Scales each layer's stream $x_l \to \alpha_l x_l$ via its base (`pre_encode.out` or `L{l-1}.norm_out`) and four branch outputs. `residual_stream_alphas` sets $\alpha_l = \min(1, \sqrt{12288 / S_l})$ (`LN_UNGUARDED_TARGET_SUM_X2 = 12,288`, `3/8` of `32,768`) floored by `min_alpha_l0 = 0.05` on layer 0 (tracked multiplicatively across stages via `relative_l0_floor`) and by $\alpha_l \ge \sqrt{\varepsilon_{\text{FP16}} / (2\times 10^{-3} \cdot \text{min\_var}_l)}$ on layers `1..23` (`LN_EPS_FP16 = 2^-14`, `LN_MAX_EPS_OVER_MIN_VAR = 2e-3`). Placed *after* centering/conv-BN (which alter $\sum x^2$) and *before* MHA/Pre-LN/head gauges (since $\alpha_l$ unbalances `linear_out` against `linear_v`).
4. **`zero_attention_key_bias`:** Exploits softmax translation invariance ($\text{softmax}_s(\ell_{ts} + c_t) = \text{softmax}_s(\ell_{ts})$) to zero key biases (`linear_k.bias`, generic `k_proj.bias` when no RoPE keys are present, and `linear_pos.bias`) before `balance_mha_gauges`, avoiding wasted norm budget on irrelevant constant offsets.
5. **`fold_attention_value_bias`:** Exploits the softmax convex-combination identity ($\sum_s a_{ts}(W_V x_s + b_V) = (\sum_s a_{ts} W_V x_s) + b_V$) whenever both `b_V` and an explicit finite `b_O` exist, folding $b_O \leftarrow b_O + W_O b_V$ and $b_V \leftarrow 0$ before `balance_mha_gauges`.
6. **`balance_mha_gauges` (`BalanceMode.L2`):** Balances two bilinear pairs via geometric-mean scaling $g = \sqrt{\text{norm}_{\text{down}} / \text{norm}_{\text{up}}}$ (`balancing_scale`):
   * $(W_V[i], b_V[i]) \mathrel{*}= g_i$ and $W_{\text{out}}[:, i] \mathrel{/}= g_i$,
   * $(W_Q[i], b_Q[i], u_{\text{pos}}[i], v_{\text{pos}}[i]) \mathrel{*}= g_i$ and $(W_K[i], b_K[i], W_{\text{pos}}[i], b_{\text{pos}}[i]) \mathrel{/}= g_i$.
7. **`balance_pre_ln_columns`:** Equilibrates LayerNorm affines $(\gamma_j, \beta_j)$ with downstream input column norms across `97` Pre-LN blocks (`4` per layer $\times 24$ + `L23.norm_out -> joint.enc`) by $d_j = \text{clip}(\|W[:, j]\|_2 / \text{median}, 1/4, 4)$, guarding columns with $|\gamma_j| < 10^{-3}$ or scaled $|\gamma_j|, |\beta_j| > 64$.
8. **`center_joint_softmax_nullspace`:** Subtracts column and bias means separately across the token+blank slice (`0..8192`) and duration slice (`8193..8197`) of `joint.joint_net.2` (leaving `softmax` invariant; moves `tok_weight_mean` from `-1.0797` to `-4.05e-13` and `blank_bias` from `1.7407` to `1.0021`).
9. **`balance_joint_relu_gauge` (`BalanceMode.L2`):** Uses ReLU positive homogeneity ($\operatorname{ReLU}(z/\alpha) \cdot \alpha = \operatorname{ReLU}(z)$) to balance augmented input rows $[W_{\text{enc}} \mid b_{\text{enc}} \mid W_{\text{pred}} \mid b_{\text{pred}}]$ against `joint.joint_net.2.weight` columns. Executed *after* step 8 because scaling zero-mean columns preserves zero mean.

Additional universal model-agnostic exact gauges & static verification in [`gauges.py`](../python/ane_weights/gauges.py):

Neither of the next two gauges is in `ALGEBRAIC_GAUGE_ORDER` or `REGAUGE_ORDER`; both are exact (`enc_proj` changes by `8.7e-6` / `5.0e-6` relative on real clips) and both were measured on the published `model.safetensors` and left out because they change nothing that is deployed (see [§5](#5-audited-alternatives-measured-not-adopted)).

* **`rotate_mha_head_gauge`:** Applies per-head symmetric involutory Walsh-Hadamard rotations $R = H_{d_{\text{head}}} / \sqrt{d_{\text{head}}}$ ($R = R^T$, $R^2 = I$) to V/O pairs ($W_V[h] \leftarrow R W_V[h]$, $b_V[h] \leftarrow R b_V[h]$, $W_O[:, h] \leftarrow W_O[:, h] R^T$) and non-RoPE Q/K pairs ($W_Q[h], b_Q[h], W_K[h], b_K[h], W_{\text{pos}}[h], b_{\text{pos}}[h], u_{\text{pos}}[h], v_{\text{pos}}[h]$), gated per head/pair **strictly** to cases where worst per-row Q8 `rel_l2` (`_rows_q8_rel_l2_max`) improves.
* **`sort_q4_group_permutations`:** Permutes FFN hidden channels ($P W_1, W_2 P^T$, and $P b_1$ if present) across `feed_forward[12].linear1/linear2` and `fc1/fc2` by row $L_2$ norm to minimize scale variance inside contiguous `32`-row Q4 palettization groups while preserving element-wise activations bit-for-bit.
* **`static_accumulator_certificate`:** Evaluates the closed-form post-LN Cauchy-Schwarz bound $\|w \odot \gamma\|_2 \sqrt{D} + |w \cdot \beta| + |b|$ against `ANE_M2_ACC_LIMIT = 32,768.0` for every post-LN linear, partitioning ops into `certified_safe_ops` and `audit_required_ops` (also emitted as `static_certificate` by `audit_ane_weights`).

#### Checkpoint Health Statistics (`checkpoint_health_stats`)

Computed across every `>= 2D` float tensor with `>= 128` elements: `max_ln_sum_x2` (worst emitted LayerNorm $\sum x^2$), `max_folded_dw_l1`, `q8_outlier_matrices` (FastConformer/`joint.enc` linears with any row `> 0.04` under `ane_q8_row_rel_l2`), `median_abs_mean`, `median_kurtosis` (raw 4th standardized moment), `median_gini` (over $|w|$), plus `tok_weight_mean` and `blank_bias`.

#### Dynamic-Range Limit of Static Residual Scaling vs. the Per-Frame Peak Guard

Static residual scaling $x_l \mapsto \alpha_l x_l$ obeys $\text{LayerNorm}(\alpha_l x_l; \varepsilon_{\text{FP16}}) = \text{LayerNorm}(x_l; \varepsilon_{\text{FP16}} / \alpha_l^2)$: shrinking the stream by $\alpha_l$ amplifies LayerNorm's fixed hardware epsilon ($\varepsilon_{\text{FP16}} = 2^{-14}$) by $\alpha_l^{-2}$ relative to the input variance. Keeping the worst-frame sum $\alpha_l^2 S_l \le T$ (`LN_UNGUARDED_TARGET_SUM_X2 = 12,288`) while keeping $\varepsilon_{\text{FP16}} / (\alpha_l^2 \sigma_{\min,l}^2) \le \rho_{\max}$ (`LN_MAX_EPS_OVER_MIN_VAR = 2e-3`) is simultaneously feasible **if and only if**:

$$
\frac{S_l}{\sigma_{\min,l}^2} \le \frac{T \cdot \rho_{\max}}{\varepsilon_{\text{FP16}}} = \frac{12,288 \cdot 2\times 10^{-3}}{2^{-14}} \approx 4.03 \times 10^{5},
$$

which, dividing by channel width $D = 1{,}024$, bounds the per-channel variance dynamic range $\text{RMS}_{\max}^2 / \sigma_{\min,l}^2 \le 393.2$ (**$\mathbf{25.9\text{ dB}}$** at $T = 12{,}288$, or **$30.2\text{ dB}$** at the hard `32,768` ceiling). Whenever a layer's peak-to-quiet-frame power ratio exceeds that $25.9\text{ dB}$ budget (real speech swings $> 50\text{ dB}$), no single static $\alpha_l$ can prevent `32,768` accumulator overflow on `0 dBFS` peaks without distorting quiet-frame normalization (`variance_limited_layers`). By contrast, the per-frame peak guard $x / \max(0.25\,\text{peak}(x), 1)$ is the identity on every frame with $\text{peak}(x) \le 4$ ($\varepsilon_{\text{eff}} = \varepsilon_{\text{FP16}}$) while dynamically normalizing loud frames. Accordingly, Stages 1 and 3 in `pipeline.py` parse `recommended_ln_guard = LnGuard(gauge["recommended_ln_guard"])`: when `recommended_ln_guard == LnGuard.ALL` (variance-limited layers present), `gauges_and_residual_scale` is recorded as `SKIPPED` rather than evaluating a guaranteed-overflowing `LnGuard.L0_ONLY` graph, falling directly to `LnGuard.ALL`.

* **Stage 1 (`gauges_and_residual_scale` -> `ROLLED_BACK` / `SKIPPED`):** On centered stock weights, `raw` LayerNorm $\sum x^2$ peaked at `879,753,024.0` (`layers_needing_ln_guard = [0, 1, 2, 23]`). Layers `[1, 2, 23]` hit the quiet-frame variance floor (`variance_limited_layers = [1, 2, 23]`), preventing `alpha` from pulling $\sum x^2$ under `12,288` without corrupting LayerNorm's `2^-14` epsilon on quiet frames. Deploying `ln_guard = "l0"` left those layers unguarded, producing `sticky_inf_count = 19` (`max_ln_sum_x2 = 102,130.14`, fitness `0.0052`), so Stage 1 fell back to `algebraic_gauges_only` with `ln_guard = "all"` (`sticky_inf_count = 0`, `max_ln_sum_x2 = 1515.15`, fitness `0.2980` `KEPT`).
* **Stage 3 (`all_layer_guard` -> `ROLLED_BACK`):** After Stage 2 distillation (`ln_guard = "l0"`), `sticky_inf_count = 3` (`max_ln_sum_x2 = 50,466.34` on `[0, 2]`). Wrapping all layers (`ln_guard = "all"`) eliminated overflows (`sticky_inf_count = 0`, `max_ln_sum_x2 = 1351.67`) and improved WER (`2.01% -> 1.86%`) and fillers (`20 -> 17`), **but** because Stage 2 trained L1..L23 unguarded against `LN_EPS_FP16`, switching to `0.25`-peak guarded LayerNorms shifted `nonspeech_tokens` from `57` to `59`, raising `composite_loss` from `334.594` to `338.362` (`> 1.0` `LOSSY_STEP_MAX_LOSS_INCREASE`). Thus `ln_guard = "all"` on the lossless Stage 1 canonical checkpoint proved safer and was retained.

---

### Stage 2: ANE-STE Fake-Quant Distillation ([`distill_ane.py`](../python/ane_weights/distill_ane.py), [`tts_corpus.py`](../python/ane_weights/tts_corpus.py))

* **Teacher & corpus:** Frozen FP16 `model.stock.safetensors` teacher targets (`sub_feat`, `teacher_h23`, greedy TDT `step_t`, `pred_vecs`, `teacher_logits`) extracted over `48` Kokoro-82M `neural_tts_train` clips (`8` voices; `clean`, `noise_hvac`, `reverb`, `tail_breath`) + `12` `-52 dBFS` quiet copies + paired concatenations (`76` training items, `batch_size = 4`, `epochs = 2`, `lr = 2e-5` with `8%` linear warmup and cosine decay to `0.1 * lr`, `max_grad_norm = 1.0`).
* **Clean-teacher denoising & right-edge streaming frontier mode (`distill-ane`):** `apply_condition_pair` ([`acoustics.py`](../python/ane_weights/acoustics.py)) pairs noisy multi-condition student audio (`quiet`, `reverb`, shoebox-RIR 8-talker `cafe_babble`) with sample-aligned dry clean teacher targets; `--live-frontier-stride` (`conditioned_live_window` / `live_frontier_condition_pair`) adds truncated streaming prefixes tapered (`12 ms` raised-cosine) and padded (`240 ms` trailing zeros, matching C++ `LiveStream::conditioned_window`) supervised against full-utterance bidirectional teacher frames (`valid_samples` + `--frontier-loss-boost` on the rightmost `240 ms` + `--joint-norm-anchor`) across declarative and 6-language `MULTILINGUAL_INTERROGATIVE_PROMPTS`.
* **Hardware-exact STE forward (`ane_student_forward`):**
  * **Activation LUT STE (`ane_lut_ste`):** Evaluates exact 65,536-entry `uint16 -> fp16` M4 Max `sigmoid` and `silu` LUTs in the forward pass with smooth analytical derivatives in the backward pass.
  * **Weight STE (`_quant_ste_op`):** In `q8` mode (`distill_precision="q8"`), applies `ste_q8_per_row` (symmetric per-row INT8 with `2^-14` FP16 scale floor) across all non-FP16 ops (`24` ops kept in FP16). In `q4` mode, applies `ste_q4_kmeans` (`fast_mlx_kmeans_group32`, `group_size=32`, `16` FP16 centroids refreshed per epoch and snapped every `snap_interval`).
  * **Loss:** `1.0 * tok_kl + 0.5 * dur_kl` (`kl_temp = 1.5`) `+ 2.0 * mse(h23) + 1.0 * (1 - cos(h23))` plus unguarded LayerNorm quadratic barrier (`1e-4` above `sum(x^2) = 10,000`) and headroom penalty (`1e-3` above `|x| = 64.0`), interleaved with `0 dBFS` stress-clip penalties.
* **`MuonHybridOptimizer`:** Applies quintic Newton-Schulz orthogonalization (`5` steps, coefficients `3.4445, -4.7750, 2.0315`, Nesterov momentum `beta = 0.95`, step `lr * 0.2 * sqrt(max(rows, cols))`, weight decay `1e-5`) to all 2D matrices with `min(rows, cols) >= 16`, and standard AdamW (`weight_decay = 1e-5`) to 1D biases, LayerNorm vectors, and 3D pointwise conv weights.

---

### Stage 4: Breath-Subspace Projection & Bounded CMA-ES Calibration ([`transforms.py`](../python/ane_weights/transforms.py), [`cma_es.py`](../python/ane_weights/cma_es.py))

* **4a. Activation-space breath/disfluency orthogonal projection (`suppress_breath_subspace`):**
  1. Collects `h_23` encoder states on multi-voice speech (`5,072` frames) and breath/nasal-hum/sigh/vocal-fry trigger windows (`242` frames).
  2. Computes an orthonormal speech basis $V_s \in \mathbb{R}^{1024 \times 801}$ from the top right-singular vectors of uncentered `h_speech` capturing `99.20%` (`DEFAULT_SPEECH_VARIANCE = 0.992`) of speech energy.
  3. Projects `h_noise` onto $(I - V_s V_s^T)$ and runs SVD + rank tolerance $\max(N, d)\varepsilon_{\text{data}}\|H_{\text{noise}}\|_F$ + double re-orthogonalized QR to isolate `rank = 2` non-speech directions $U_\perp$ (`orthogonality_max_abs = 8.87e-17`, capturing `3.29%` of noise energy vs. `0.0071%` of speech energy).
  4. Projects `joint.enc.weight` right-orthogonal to $U_\perp$: $W_{\text{enc}} \leftarrow W_{\text{enc}}(I - U_\perp U_\perp^T)$ (`rel_l2_weight_delta = 0.00170`). `nonspeech_tokens` dropped `57 -> 54`, `filler_words` `20 -> 19`, fitness `0.2980 -> 0.3139` (`KEPT`).
* **4b. Bounded $(\mu/\mu_w, \lambda)$-CMA-ES head refinement (`refine_head`, `HeadParamSpace`):**
  * Optimizes `19` bounded parameters (`<= MAX_HEAD_DIM = 32`): `[log_s_enc, log_s_pred, d_blank, d_dur[0..4], d_tok[0..10]]` (`DEFAULT_CONTROL_PIECES` tokens present in `tokenizer.vocab`: `▁A`, `▁and`, `▁an`, `▁N`, `▁E`, `▁log`, `its`, `ets`, `.`, `,`, `?`), folding `exp(log_s_*)` into `joint.enc.{weight,bias}` / `joint.pred.{weight,bias}` and offsets into `joint.joint_net.2.bias`.
  * **Tight box bounds:** `|log_s_enc|, |log_s_pred| <= 0.25`, `|d_blank| <= 0.15` (`--max-abs-blank`, capping blank-vs-token odds shift at $\exp(0.15) \approx 1.16\times$ so silence cannot be bought with delayed commits or deleted quiet speech), `|d_dur| <= 0.35`, `|d_tok| <= 0.75`.
  * **Objective & dual gate:** Minimizes `CalibScore.selection_loss + 10.0 * nonspeech_tokens + 1e-3 * mean((x / upper)^2)` (where `selection_loss` penalizes deletions at `1.25x` and punctuation mismatches at `0.5x`) over `600` evaluations (`50` generations, `sigma0 = 0.3`). Commits only if `strictly_better` holds on both `24`-clip `fit` (`loss 0.0402 -> 0.0287`, `WER 3.065% -> 2.299%`) and disjoint `24`-clip `val` (`loss 0.0578 -> 0.0558`, `0` nonspeech tokens, `WER 5.179% -> 5.179%`), followed by `GATE_CALIBRATION` on `EvalBundle`.
  * **Outcome:** `blank_bias` moved `+0.0788` (`1.0021 -> 1.0809`), `nonspeech_tokens` fell `54 -> 37`, `filler_words` `19 -> 18`, `quiet_norm_wer_pct` `2.10% -> 1.40%`, fitness `0.3139 -> 0.4331` (`KEPT`).

---

### Stage 5: Q8 Row Clipping, GPTQ & Dual CoreML Export ([`transforms.py`](../python/ane_weights/transforms.py), [`gptq.py`](../python/ane_weights/gptq.py), [`parakeet_coreml.py`](../export/parakeet_coreml.py))

1. **`optimize_q8_row_clipping` (`whole_matrix_only=True`):** Searches clip thresholds $\alpha \cdot \text{peak}$ ($\alpha \in [0.70, 0.99]$, `max_clip_frac = 0.005`) against the bit-exact `ane_q8_quantize_rows` (`MilBlob::add_linear` / `linear_quantize_weights`) quantizer. Persists clipped rows only when every row of a blob matrix becomes INT8-eligible (`rel_l2 <= 0.04`), skipping forced-FP16 matrices (`L0.att_out`, `L0..L2.pw2`). Out of `241` scanned matrices (`140` outlier rows across `21` matrices), `2` rows were clipped (`rel_l2_weight_delta = 4.30e-5`), reducing `q8_outlier_matrices` from `21` to `19` (`138` outlier rows; `15` unrescuable + `1` forced-FP16 skipped) with identical `0.4331` MLX fitness (`KEPT`).
2. **Sequential $\Sigma_X$-GPTQ & Closed-Form Bias Correction (`run_sequential_parakeet_gptq`, `gptq_quantize_linear`):** Propagates quantized outputs layer-by-layer (`ane_ln = LnGuard.ALL`), accumulating sample mean $\mu = \frac{1}{N} \sum x$ and uncentered second moment $S = \frac{1}{N} \sum x^T x$. For bias-free ops, GPTQ optimizes against uncentered $H = 2S$; for any op/slice with a bias tensor `b` (including `joint.enc.bias` and per-slice biases of stacked QKV/up ops), it forms the PSD-clamped centered covariance $\Sigma_X = S - \mu\mu^T$ ($H = 2\Sigma_X$, damped by `damp_frac = 0.01` via reversed-permutation Cholesky) and applies the exact least-squares bias update $\hat{b} = b + (W - \hat{W})\mu$ (retaining `return_biases=True` + `apply_gptq_ops_to_weights` so corrected biases flow to safetensors and `parakeet_coreml.py`'s `joint.enc.bias` input). Runs blocked (`blocksize = 32`) column error compensation:
   * **`q8`:** Quantizes rows to symmetric INT8 (`scales` floored at `2^-14` and rounded to FP16) while pinning each row's peak element to its quantized code so `coremltools` re-derives the identical scale and INT8 codes.
   * **`q4`:** Computes Hessian-diagonal-weighted 1D FP16 k-means (`weighted_kmeans_1d_fp16`, `<= 16` centroids per `group_size = 32` rows), snaps via GPTQ, and extracts exact zero-loss LUTs in `parakeet_coreml.py` (`_exact_q4_lut_fn`); protects layers `{0, 22, 23}`, `joint.enc`, and `Q4_OUTLIER_UNI_REL > 2.0` ops in `q8`/`fp16`.
3. **CoreML MLProgram Export & `eval-stream` Verification:** Both `q8` and `q4` bundles (`encoder_t32.mlmodelc`, `encoder_t112.mlmodelc`, `cpu_head.safetensors`) are compiled with `--fast-ane --gptq` (`ln_guard = "all"`), removing `common::fuse_conv_scale` so `DW_CONV_PRESCALE = 0.125` + `_sc` restore stays intact. `MLComputePlan` confirms **`1,729 / 1,729` ANE ops** (`0` CPU, `0` GPU) on both buckets (`657.7 MB` / `665.6 MB` for `q8`; `426.5 MB` / `434.4 MB` for `q4`), with an end-to-end `eval-stream` fitness of **`7.38`** (`7.3799`) on `q8` and **`7.52`** (`7.5228`) on `q4`, `0` non-speech tokens, `0` filler words, and `0` sticky-`Inf` events. Those scores are not comparable with the `0.2980` MLX baseline of Stage 0; the stock checkpoint through the same export and `eval-stream` scores `2.49` (see the same-backend comparison in §1).

---

## 3. Vocabulary & Tokenization (`tokenizer.vocab` vs. `vocab.txt`)

Inspected directly on `parakeet/tokenizer.vocab` and [`src/asr/parakeet/tdt_decoder.cpp`](../src/asr/parakeet/tdt_decoder.cpp) / [`python/ane_weights/safetensors_io.py`](../python/ane_weights/safetensors_io.py):

* **Line count & layout:** `tokenizer.vocab` contains **`8,192`** lines (`VOCAB = 8192`, token IDs `0..8191`) formatted as `<piece>\t<score>`:
  * **Indices `0..273` (`274` entries, score `0`):** `264` special/control tokens (`<unk>`, `<|nospeech|>`, `<pad>`, `<|endoftext|>`, `<|startoftranscript|>`, `<|pnc|>`, `<|nopnc|>`, language tags `<|aa|>..`, emotion tags `<|emo:*|>`, `<|spltoken25|>..<|spltoken29|>`) plus the `10` ASCII digits `'0'..'9'` at indices `234..243`.
  * **Indices `274..8191` (`7,918` entries, integer BPE merge-order scores `0` down to `-7917`):** `4,172` word-initial SentencePiece pieces prefixed with `▁` (`U+2581`, e.g., `▁s`, `▁d`, `▁keres`, `▁telefon`, `▁`) and `3,746` continuation/single-character pieces (`en`, `er`, `in`, `es`, `Ы`, `€`, `£`, `Œ`).
  * **Byte-fallback vs. character pieces:** `tokenizer.vocab` contains **`0`** `<0xNN>` byte-fallback tokens (its tail uses single-character Unicode symbols instead), though both `decode_piece()` in `tdt_decoder.cpp` and `detokenize_words()` in `safetensors_io.py` implement `<0xNN>` hex-byte decoding plus `well_formed_utf8()` (`U+FFFD` replacement) defensively.
* **How Parakeet TDT uses `tokenizer.vocab`:**
  * `read_pieces()` (`tdt_decoder.cpp`) and `load_vocab()` (`safetensors_io.py`) split strictly on `\n`, strip `\t<score>`, and assert `8,192` pieces.
  * In the TDT joint output (`outputs = 8,198`), rows `0..8191` index `tokenizer.vocab`, row `8192` (`blank`) is `<blank>` (absent from `tokenizer.vocab`), and rows `8193..8197` select TDT duration skips `(0, 1, 2, 3, 4)`.
  * `decode_piece()` skips `<unk>`, `<pad>`, and `<|...|>`, translates `▁` (`\xE2\x96\x81`) to `' '`, and drops spaces before `.`, `!`, or `?`. `detokenize_words()` groups pieces into `Word` spans (`80 ms` = `1,280` samples per encoder frame), computes geometric-mean token confidence and runner-up probability margin, and filters vocalized hesitations via `is_hesitation()`.
* **`vocab.txt` is unused:** `vocab.txt` (`7,918` WordPiece-style lines such as `##en`, `s`, `d`, `##er` matching indices `274..8191`) is **not read anywhere** in C++ runtime, CoreML export, or Python `ane_weights` tooling. `ane-dictate download` ([`src/cli/download.mm`](../src/cli/download.mm)) fetches only `model.safetensors` and `tokenizer.vocab`, and `COMPANION_FILES` in `safetensors_io.py` carries only `("config.json", "tokenizer.vocab", "tokenizer.model")`.

---

## 4. Runtime Hotword Shallow Fusion & Offline Vocabulary Learning

Domain terms, proper nouns, and hyphenated/cased identifiers are supported without modifying encoder weights via [`src/asr/parakeet/hotwords.{hpp,cpp}`](../src/asr/parakeet/hotwords.cpp) and [`python/ane_weights/vocab_learn.py`](../python/ane_weights/vocab_learn.py):

* **Zero-allocation BPE trie (`HotwordTrie`):** User `hotwords` (`vocab.json` or plain-text `vocab.txt`) are BPE-encoded against `tokenizer.vocab` (as written, lowercase, title-case, and capitalized-words variants) and compiled into a flat array-backed Aho-Corasick trie (`Node`/`Edge`) with failure links. At decode time (`tdt_decoder.cpp` → `HotwordTrie::apply_logits`):
  * **Evidence-scaled boost.** The edge that follows `depth` matched tokens of a hotword with boost `b` (default `2.5`, clamped to `6`) adds `min(b · (1 + 0.75 · depth), 6)`. At `depth = 0` it adds `b` if the token is the whole hotword, `0.25 · b` for the first piece of the hotword as written, and `0` for the first piece of a derived case variant, which is then boosted from its second token on. First pieces are mostly one or two letters (`▁C` of `CoreML`, `▁A` of `Ane-dictate`, `▁La` of `LayerNorm`): a flat `2.5` on them re-cased and replaced ordinary words on every word start.
  * **Failure-arc traversal.** Boosts are applied for the state and for every node on its failure chain down to the root (each suffix of the emitted tokens that is a hotword prefix); a token present on several of them is boosted once, by the longest match. A word that only shares its first token with some hotword therefore no longer switches off the hotword that follows it, and overlapping phrases continue through their common suffix, as `advance` already did for the state itself.
  * **Acoustic gate.** A boost applies only where `logit[token] >= logit[<blank>] - 6` (root edges) or `- 8` (inside a hotword), so silence and confident speech are untouched.
* **Canonical replacements & live reload:** Multi-word case-insensitive `spoken -> replacement` rules normalize output forms (e.g., `"ane dictate" -> "ane-dictate"`). macOS auto-discovers `$XDG_CONFIG_HOME/ane-dictate/vocab.{json,txt}` or `~/.config/ane-dictate/vocab.{json,txt}` and hot-reloads via `ane-dictate reload-vocab` / `RELOAD_VOCAB`; iOS persists rules to `Documents/vocab.json` via `VocabEditorSheet`.
* **Offline learner (`ane-weights vocab learn`) & eval:** Supports `heuristic`, `claude`, `ollama`, and `auto` backends over transcript logs, evaluated alongside multilingual regression testing (`ane-weights eval multilingual`). Applying `--vocab` raises domain jargon recall from `25.0%` (`4/16`) to **`81.25%` (`13/16`) batch** (`norm_wer 52.38% -> 19.05%`) and **`75.0%` (`12/16`) live** (`norm_wer 59.52% -> 30.95%`) on both `parakeet-coreml:q8` and `parakeet-ane:q8`, with `0.0%` clean WER, `0` clean transcripts changed (`clean_transcripts_changed`: any difference from the transcript without the vocabulary, which also catches a re-cased word that neither WER nor the jargon count sees) and `0` silence insertions.

Measured before and after the evidence-scaled boost (`parakeet-coreml:q8`, batch / live; "flat" is a `2.5` boost on every edge of the state alone):

| Suite | Metric | No vocab | Flat boost | Evidence-scaled + failure arcs |
| :--- | :--- | ---: | ---: | ---: |
| `eval multilingual` jargon (`16` terms, `4` clips) | recall | `4 / 4` | `10 / 9` | **`13 / 12`** |
| | `norm_wer` | `52.38% / 59.52%` | `26.19% / 42.86%` | **`19.05% / 30.95%`** |
| Second term set (`12` other terms, `2` voices, `50` occurrences) | recall | `33 / 27` | `40 / 36` | **`45 / 40`** |
| | `norm_wer` | `21.32% / 31.62%` | `11.76% / 16.91%` | **`4.41% / 11.76%`** |
| Hotword right after a word that is a hotword's first token (`36` occurrences) | recall | `17 / 16` | `23 / 20` | **`24 / 21`** |
| `eval quality` clean speech (`34` clips, `646` words) with the jargon vocabulary loaded | normalized word errors | `10 / 8` | `17 / 19` | **`11 / 9`** |
| `eval quality` clean speech with the second vocabulary loaded | normalized word errors | `10 / 8` | `13 / 17` | **`10 / 8`** |

The constants `0.25` and `0.75` are the knee of a sweep over these suites (entry scale `0 / 0.25 / 0.5 / 1`, depth gain `0 / 0.5 / 0.75 / 1`): a larger entry scale buys `+1` to `+3` hits for `+3` clean-speech errors, and gain `1.0` starts completing hotwords in clean control sentences (`0 -> 3` live errors). The flat boost's "`0.0%` clean WER" held on the two clean control clips only: on the `34`-clip quality suite it added `7 / 11` word errors (`apostle -> Apostle`, `middle classes -> Middle Classes`, `first principles -> Fuls`, `Leighton's -> Layton's`). The remaining `+1 / +1` is `Leighton's -> Layton's` (`▁La` is the first piece of `LayerNorm` as written) and, live, `Waky -> Walkie` (`▁W al` of `Walduk`). The failure arcs alone change nothing on the first four suites once derived variants carry no entry boost; on `12` clips with overlapping phrases (`"Grafana Tailscale dashboard"` + `"Tailscale Waldukat"`, audio `"Grafana Tailscale Waldukat"`) they lower live `norm_wer` from `34.72%` to `31.94%` at equal recall (`9/12` batch, `7/12` live).

---

## 5. Audited Alternatives (Measured, Not Adopted)

Each of these was measured on the published checkpoints (`model.stock.safetensors`, `model.safetensors`) and real clips before being left out. "Bundle" is `build_eval_bundle` (`36` speech, `8` quiet, `46` non-speech clips); MLX numbers use the exported graph's LayerNorm (`LnGuard.ALL`), `eval-stream` numbers are `batch / live`.

* **"The LayerNorm overflow of layers `[0, 1, 2, 23]` comes from 2–5 massive-activation sink channels."** True for layer `23` only. At the `norm_out` input over `45` clips (clean, `-52 dBFS`, `0 dBFS`, stress, non-speech; identical on stock and tuned weights):

  | Layer | Top-1 / top-5 share of $\sum x^2$ per clip (median) | Top-5 share at the peak frame | Participation ratio | Same top-5 channels across clips (mean Jaccard) | Top channel constant in time ($\bar{x}^2 / \overline{x^2}$) | $\max \sum x^2$: speech / all clips |
  | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
  | `0` | `4.5% / 11.8%` | `20.8%` | `186` | `0.54` | `0.00` | `1.54e9 / 1.54e9` |
  | `1` | `4.8% / 13.3%` | `15.7%` | `154` | `0.55` | `0.04` | `2.35e5 / 2.53e7` (HVAC noise) |
  | `2` | `4.6% / 13.7%` | `19.1%` | `146` | `0.51` | `0.04` | `3.97e5 / 8.34e7` (glottal click) |
  | `23` | `27.9% / 85.2%` | `96.8%` | `5` | `0.74` | `0.97` | `1.24e7 / 1.24e7` |

  Layer `0` carries the subsampling output itself (the layer input holds `1.07x` of the peak-frame sum, spread over `~190` channels). Layers `1` and `2` sit at `2e5` to `4e5` on any speech (dynamic range `4 dB` over the quietest frame) and reach `100x` to `200x` that on HVAC noise and clicks, with the convolution branch holding up to `0.75` of the peak frame: a transient of the depthwise convolution, `24` to `27 dB` over the quiet-frame floor, not a few channels (removing the top five leaves `89%` to `95%`). Layer `23` does have four constant channels (`314`, `529`, `918`, `981`, in the top five of all `45` clips); without its top five channels its sum is still `2.98e5`, nine times the accumulator limit. Clamping "sink channels" would not remove the guard on any of the four layers; the per-frame peak guard handles both cases.
* **`rotate_mha_head_gauge`.** `134` V/O and `141` Q/K heads rotated (`168` tensors, relative weight change `0.383`), worst attention row `ane_q8_row_rel_l2` `0.0335 -> 0.0280`, mean `0.00835 -> 0.00825`. No attention matrix is over the `0.04` threshold before or after, so `q8_outlier_matrices` stays `19` and outlier rows stay `138`: the same ops are INT8 and FP16 as before.
* **`sort_q4_group_permutations`.** Group row-norm spread `2.944 -> 0.049`; plain 16-centroid k-means error of the `42` Q4 `linear1` matrices `0.1145 -> 0.1091` (`-4.7%`); `linear2` is only column-permuted and unchanged. Under GPTQ (real activations of layers `2, 8, 14, 20`), the output error of `linear1` is unchanged (`0.991x`) and that of `linear2` rises `1.20x` (up to `1.65x`): the permutation orders its columns by ascending activation energy, the worst order for column-wise error compensation. End to end (sequential Q4 GPTQ on the `320` calibration clips, bundle): `enc_proj` relative error on speech `0.1776 -> 0.1800`, WER `2.01% -> 2.17%`.
* **Descending-`diag(H)` column order inside GPTQ.** Per op, held-out output error `0.88x` to `0.96x` for the LayerNorm-fed ops but `1.05x` to `1.08x` for `linear2`; end to end `enc_proj` speech error `0.1776 -> 0.1733` on Q4 and `0.0195 -> 0.0233` on Q8, WER unchanged (`2.01%`). Not a win on both precisions.
* **Sensitivity-ranked Q4/Q8 selector.** The two reorderings above move the end-to-end Q4 encoder error by `-2.4%` and `+1.3%` while the bundle WER moves by at most one word and the MLX non-speech count swings between `23` and `39` tokens from quantization noise alone. No per-op ranking can be validated against a metric that noisy; the static protection (layers `{0, 22, 23}`, `joint.enc`, `Q4_OUTLIER_UNI_REL`) stays.
* **Ledoit-Wolf shrinkage and LEACE for the breath projection (Stage 4a, on the Stage 1 weights, MLX, bundle; baseline `57` non-speech tokens, `20` fillers):**

  | Variant | Non-speech tokens | Fillers | WER / quiet WER | `joint.enc` relative change | Multilingual word errors (`de fr es it nl pl`, code-switch; `151` words) |
  | :--- | ---: | ---: | ---: | ---: | ---: |
  | none | `57` | `20` | `2.01% / 2.10%` | – | `12` |
  | `suppress_breath_subspace`, rank `1 / 2 / 4 / 8` | `57 / 54 / 60 / 60` | `20 / 19 / 21 / 21` | `2.01% / 2.10%` (rank 1: `1.40%`) | `0.0012` to `0.0035` | `12` |
  | LW-shrunk generalized eigenvectors, rank `1 / 2 / 4 / 8` | `54 / 55 / 53 / 49` | `20 / 20 / 22 / 20` | `2.01% / 2.10%` | `0.027` to `0.076` | `12` |
  | LEACE, empirical $\Sigma_{xx}$ | `29` | `13` | `2.01% / 2.10%` | `0.563` | `12` |
  | LEACE, LW-shrunk $\Sigma_{xx}$ | `38` | `16` | `2.01% / 2.10%` | `0.103` | `12` |

  No variant changes a word on any language. LEACE looks far better in MLX (on the final checkpoint: `37 -> 17` tokens, `18 -> 10` fillers); the empirical form does it with a `joint.enc` whose largest entry grows from `6.4` to `60.6` and `48` rows over the Q8 threshold, the shrunk form keeps the matrix INT8-clean (worst row `0.021`). Through `eval-stream`, though, where the voice-activity gate and the hesitation filter already remove what the projection targets, LW-LEACE on the final checkpoint does not help: `parakeet-ane:q8` non-speech words `6 / 2 -> 2 / 2`, live WER `2.94% -> 3.10%`, commit lag `0.524 -> 0.563 s`, fitness `3.777 -> 3.766`; `parakeet-mlx:q8` non-speech `6 / 0 -> 4 / 2`, quiet live WER `1.40% -> 2.10%`, fitness `9.32 -> 3.90`. The MLX gain does not transfer, so the rank-2 projection (which is fragile in rank, but gated) stays.
* **ILME on the TDT joint** (`logits - λ · log_softmax(joint(0, g_u))`, `parakeet-coreml:q8`, bundle fitness / bundle live WER / `eval quality` normalized live WER / jargon recall with `--vocab` batch, live):

  | $\lambda$ | Non-blank tokens only | Non-blank, token mass preserved | All outputs incl. `<blank>` |
  | ---: | ---: | ---: | ---: |
  | `0` | `8.04` / `3.25%` / `1.24%` / `10, 9` | | |
  | `0.1` | `3.60` / `3.87%` / `1.55%` / `9, 8` | `7.52` / `3.41%` / `1.55%` / `9, 8` | `2.20` / `4.18%` / `2.48%` / `9, 7` |
  | `0.2` | `2.08` / `4.80%` / `2.01%` / `9, 7` | `6.52` / `4.02%` / `1.86%` / `9, 8` | `0.45` / `4.95%` / `2.94%` / `9, 7` |
  | `0.35` | `0.86` / `5.88%` / `2.63%` / `8, 7` | `3.03` / `6.50%` / `2.48%` / `8, 7` | `0.13` / `8.67%` / `4.33%` / `7, 7` |
  | `0.5` | `0.30` / `10.37%` / `6.97%` / `8, 6` | `2.40` / `11.77%` / `7.12%` / `8, 6` | `0.05` / `23.07%` / `10.99%` / `4, 3` |

  Bundle non-speech words (live) go `0 -> 2 / 5 / 18 / 59` in the first form and `0 -> 5 / 39 / 148 / 424` in the third; quiet live WER `1.40% -> 2.10% ... 7.69%`. The only gains are single words on two-clip language sets (`nl` `6.25% -> 0%`, `es` `5.26% -> 0%`, code-switch `38.89% -> 27.78%` from $\lambda = 0.2$) at the price of every aggregate metric. There is no $\lambda > 0$ without a regression, so no ILME knob exists in `tdt_decoder.cpp`. (The sweep ran with the earlier flat hotword boost, hence `10, 9` at $\lambda = 0$.)
* **Clamping the standard deviation or replacing `per_feature` normalization in `frontend.cpp`** (MLX, final checkpoint, bundle; `wer@L` is the WER of `12` bundle speech clips rescaled to `L` dBFS RMS):

  | Normalization | WER | Quiet (`-52 dBFS`) | Non-speech tokens | `wer@-58` | `wer@-64` | `wer@-70` |
  | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
  | `per_feature` (as shipped) | `2.17%` | `1.40%` | `37` | `2.91%` | `2.91%` | `2.43%` |
  | std floor `0.1` | `2.17%` | `1.40%` | `29` | `2.43%` | `14.08%` | `63.59%` |
  | std floor `0.25` | `2.01%` | `1.40%` | `23` | `2.43%` | `43.20%` | `90.78%` |
  | std floor `0.5` | `2.01%` | `1.40%` | `17` | `12.14%` | `87.38%` | `97.09%` |
  | std floor `1.0` / `2.0` | `2.01%` | `18.88%` / `79.72%` | `20` | | | |
  | per-clip mean, global std | `1.86%` | `79.02%` | `32` | | | |
  | global mean and std | `2.63%` | `100%` | `58` | | | |
  | one mean and std over all bins | `2.94%` | `3.50%` | `30` | | | |

  Because of the `log(mel + 1e-5)` guard the per-bin standard deviation follows the input level (median `2.37` on speech, `0.385` at `-52 dBFS`, `0.181` at `-58`, `0.067` at `-64`, `0.020` at `-70`), and `per_feature` normalization is what makes the frozen encoder level-invariant down to `-70 dBFS`. A floor on it is a level gate in disguise: it removes hallucinations on quiet noise exactly as far as it removes quiet speech. The voice-activity gate of `LiveStream` does that job with a threshold that is stated and tested (`0` live non-speech words on the bundle), so the frontend stays as it is.
* **Out of scope for a frozen checkpoint or for the ANE.** Zipformer, nGPT, PCEN, a stateless predictor and TCPGen all change the function the published weights were trained for and need the original training data and a cluster-scale training run; nothing in this pipeline (`2` epochs of distillation on `76` items, a `19`-parameter head search) can stand in for that, and the one learned-frontend property PCEN would add, level invariance, is already measured above. $E_8$ lattice vector quantization has no carrier in the deployed formats: CoreML MILBlob v2 and the raw MIL blobs hold weights as FP16, per-row-scaled INT8 or a per-group lookup table of at most 16 scalars (`constexpr_lut_to_dense`); an 8-dimensional codebook would have to be decoded on the CPU into FP16 before the ANE sees it, which gives the on-device size and speed of FP16. A layer-6 early exit needs a data-dependent branch, and the ANE executes one static, fully planned graph per bucket (`1,729 / 1,729` ops planned at compile time); an exit would be a second compiled model plus a CPU-side decision per window, for an encoder that already runs a `5.6 s` clip in `21 ms`.
* **Post-GPTQ Q4-only head recalibration & Q4-STE distillation vs. shipped `q8` (`eval-stream`, `90`-clip `build_eval_bundle`, `LnGuard.ALL`, `--fast-ane --gptq --buckets separate`):** Four Q4 retraining / recalibration candidates were evaluated head-to-head against the shipped bundles (`candA`–`candB` with `19`-DOF `full` head CMA on `24` clips; `candC`–`candD` with `8`-DOF `global` quiet-aware CMA across `80` `fit` + `80` `val` utterances including `16` `-52 dBFS` quiet speech copies and `22` non-speech windows):

  | Bundle | Fitness | Live WER | Batch WER | Quiet (`-52 dBFS`) WER | Punct F1 | Non-speech tokens | Mean lag |
  | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
  | Shipped `q8` | **`8.2490`** | `2.941%` | `2.167%` | **`1.399%`** | `75.00` | **`0`** | `0.5050 s` |
  | Shipped `q4` | `6.8097` | `3.406%` | `2.167%` | `2.797%` | `75.00` | **`0`** | `0.4671 s` |
  | Candidate A (`model.safetensors` + Q4 GPTQ + `full` CMA) | `5.3409` | `2.941%` | **`1.858%`** | `2.797%` | `76.71` | `1` | `0.4497 s` |
  | Candidate B (`model.stock.safetensors` + Q4 `muon` STE, `stride=2`, `64` clips, `2` ep + `full` CMA) | `3.8579` | **`2.632%`** | **`1.858%`** | `4.196%` | `74.67` | `2` | **`0.4265 s`** |
  | Candidate C (`candB` + `8`-DOF `global` quiet-aware CMA) | `3.8579` | **`2.632%`** | **`1.858%`** | `4.196%` | `74.67` | `2` | **`0.4265 s`** |
  | Candidate D (`model.safetensors` + warm-start Q4 `muon` STE, `stride=2`, `96` clips, `lr=1.5e-5` + `global` CMA) | `6.9052` | **`2.632%`** | `2.322%` | `3.497%` | **`77.78`** | **`0`** | `0.4669 s` |
  | Candidate E (`model.safetensors` + warm-start Q4 `muon` STE, `stride=1`, `96` clips, `lr=8e-6`, `--gptq-quiet-stride 4` + `global` CMA + `--cpu-head-dtype f16`) | `2.9855` | `4.489%` | `2.012%` | `4.895%` | `76.71` | `3` | **`0.3991 s`** |
  | Hybrid Q4 (`model.safetensors`, `--q4-policy hybrid`: `L{0,1,2,22,23}` + `joint.enc` + all `qkv/att_out/pw1/pw2` in Q8/FP16, `L3..L21` `ff1/ff2` in Q4 GPTQ, `--cpu-head-dtype f16`, `global` CMA) | `3.9446` | `4.954%` | `2.012%` | `5.594%` | `75.00` | `1` | `0.4346 s` |
  | **2-Pass Centroid-GPTQ Hybrid Q4 + ReLU-Homogeneity Head Gauge (Shipped Default)** (`--q4-policy hybrid --gptq-quiet-stride 0`, `s_log = -0.10`, `d_blank = +0.24`, `filler_attenuation = -1.20`, `--cpu-head-dtype f16`) | **`6.6191`** | `4.334%` | `2.012%` | `2.797%` | **`77.14`** | **`0`** | `0.4431 s` |

  Switching `--head-calib-mode` to `global` (`8` DOFs across `64` fit + `64` val + quiet/nonspeech slices) fixed the `val` overfitting seen in `candA`/`candB`. Solving the remaining Non-STE Hybrid Q4 degradation (`3.9446` uncalibrated) and restoring acoustic-vs-predictor joint balance + spoken question-mark (`?`) recall required two structural fixes without any STE retraining: (1) **2-Pass Alternating Centroid-GPTQ (`--gptq-quiet-stride 0`)** exported as a single weight-shared **3-bucket `encoder.mlmodelc` (`BUCKETS = (32, 64, 112)`, `522.74 MB`, `-49.6%` disk vs `1,037.57 MB` separate pair, `2,126 / 2,126 = 100.0%` ANE ops)**, where Pass 1 fits Hessian-weighted 4-bit group-32 LUT centroids from sequential OBC targets and Pass 2 re-runs exact Cholesky OBC error propagation locked onto those fixed 16-entry LUT centroids, and (2) **Weight-Space Programmed Joint Head Calibration (`apply_hybrid_q4_gptq_head_gauge`)**, compensating Stage-4 `log_s_enc = -0.2447` + `log_s_pred = +0.1193` LSTM over-dominance (`||joint.pred|| / ||joint.enc|| = 0.6538` vs stock `0.5271`) via `pred_log_scale = -0.06` (leaving `joint.joint_net.2.weight` unshrunk so encoder margins stay full-scale), `d_blank = +0.03`, `d_dot = -0.15`, `d_comma = -0.24`, `d_question = +0.20` with `question_row_scale = 1.08` on token `7956` (`?`), and `d_exclam = +0.10`. Verified across `56` fit + `56` disjoint validation + `98` wide non-speech clips (fit WER `4.49% -> 3.85%`; disjoint val WER `1.68% -> 1.51%`, loss `-17.8%`, `0` non-speech tokens), this lowered `ane-weights eval quality` batch WER from `2.17% / 1.55%` to **`1.86% / 1.24%`** (`-14.3%` relative, `clean_human` `4.00% -> 3.00%`, `100.00%` `TechRec`, `0` non-speech words), cut live commit lag on `80 ms` 1-frame ticks from `443 / 760 ms` to **`384 ms` mean (`-59 ms`) / `620 ms` p90 (`-140 ms`)** (`3.10% / 2.32%` live WER, faster across all 6 speech categories), cut M4 Max `long_en` (`17.93 s`) latency from `59.15 ms` to **`52.10 ms` (`-11.9%`)**, and raised spoken question-mark (`?`) recall to **`16 / 16` (`100%`)** in both batch and live. Calibrated Hybrid **`.q4`** is therefore the sole canonical default precision across both macOS and iOS (`coreml_q8` fallback removed).
* **Canonical FP16 `cpu_head.safetensors`:** `export/parakeet_coreml.py` writes all `23` `cpu_head.safetensors` decoder/joint tensors exclusively in validated `F16` (`src/ane/safetensors.cpp` checks finiteness and widens via NEON `f16_to_f32` at load), shrinking `cpu_head.safetensors` from `87.21 MB` to `43.61 MB` (`-50.0%`) with bit-for-bit identical 90-clip `eval-stream` accuracy on the uncalibrated `coreml_q8` export (`fitness 5.695777954802733`, live `4.1796%`, batch `2.1672%`, quiet `4.1958%`, `0` nonspeech tokens, `0` fillers, `0` sticky Infs; note that `Shipped q8`'s `8.2490` row above adds Stage-4 GPTQ + head recalibration on `--buckets separate`). Selective F16 (F16 matrices + F32 biases, `44.73 MB`) degraded to `fitness 3.1534` (`2` nonspeech tokens) due to mixed-precision joint rounding asymmetry and was rejected, and the legacy `87.21 MB` F32 export branch has been removed.
* **Why zero-op `QuaRot` Hadamard residual rotation does not commute across FastConformer `norm_out`, and the chunkwise streaming roadmap:** Unlike LLaMA-style pre-norm Transformers whose residual stream enters every block purely unnormalized (allowing $\operatorname{RMSNorm}(xH) = \operatorname{RMSNorm}(x)H$ once $\gamma$ is absorbed), FastConformer layers end with a post-block `norm_out` directly on the residual stream ([`parakeet_coreml.py`](../export/parakeet_coreml.py)) applying non-uniform per-channel affine weights $\gamma_{\text{out}}$. Unless every layer pairs orthogonal $H_{1024}$ conjugation with explicit inverse rotations or non-diagonal $\gamma_{\text{out}} = cI$ reparameterization across `norm_out`, rotating the residual stream changes the variance-normalized coordinates seen by `norm_out` and adds runtime rotation ops. Separately, the true `~10×` streaming efficiency path (`17 ms` -> `~2 ms` per tick, `447–680 ms` -> `~120–160 ms` commit lag) is a cache-aware chunkwise encoder (`T_chunk = 8` frames + `2` lookahead with fixed KV/conv rings) distilled offline from the frozen bidirectional teacher over `~500–1,000` hours of multilingual speech, which remains deferred due to cluster-scale training cost.

---

## 6. Literature Foundations & Fork Roadmap (`arXiv:2509.14128v2`, NeMo Long-Form & Riva Hybrid-CTC)

What the published model is, which of its training-time techniques this repository reuses, and what a fork that adds a language would have to do. Sources: Sekoyan et al., *Canary-1B-v2 & Parakeet-TDT-0.6B-v3* ([`arXiv:2509.14128v2`](https://arxiv.org/abs/2509.14128v2), cited below by section and table), the NVIDIA NeMo Parakeet post ([long-form inference](https://developer.nvidia.com/blog/pushing-the-boundaries-of-speech-recognition-with-nemo-parakeet-asr-models/)), and the Riva tutorial [*How to Fine-Tune a Riva ASR Acoustic Model with NVIDIA NeMo*](https://docs.nvidia.com/deeplearning/riva/user-guide/docs/tutorials/asr-finetune-parakeet-nemo.html). Numbers in §6.1–§6.4 are quoted from those sources, not measured here, unless a sentence says otherwise.

### 6.1 `Parakeet-TDT-0.6B-v3` Training Lineage

* **Data (§3.1–§3.2).** The ASR subset of the Canary-1B-v2 training set: about `660k h` across `25` European languages from Granary (a pseudo-labeled superset of MOSEL, YTC and YODAS) and the human-labeled NeMo ASR Set 3.0. The joint Canary set adds `36k h` of non-speech audio paired with empty-string targets "to teach the model when not to generate transcriptions". That empty-target training is why the stock checkpoint is already mostly silent on non-speech and why Stage 4 only has to remove a residue (`4` live non-speech words on the `90`-clip bundle, [§1](#1-stage-gated-state-machine-fitness--rollback-rules)).
* **Tokenizer (§4.1, Table 2).** One unified SentencePiece BPE vocabulary of `8,192` pieces for all `25` languages (not concatenated per-language tokenizers), trained on text balanced per language. Table 2 reports, for the Canary-1B-v2 tokenizer of that size, a compression rate on FLEURS with a cross-lingual standard deviation of `sigma = 0.220` (mean `2.534`), against `0.662` for the GPT-4o tokenizer: every language spends a similar number of pieces per unit of text, so a per-frame symbol bound such as `MAX_SYMBOLS = 10` means the same thing in each of them (our reading; the paper states only the stability). This is the `tokenizer.vocab` of [§3](#3-vocabulary--tokenization-tokenizervocab-vs-vocabtxt); a unified vocabulary is also what makes one hotword trie work for code-switched text ([§4](#4-runtime-hotword-shallow-fusion--offline-vocabulary-learning)).
* **Schedule (§4.2–§4.3).** A `24`-layer FastConformer encoder with a TDT decoder, initialized from a multilingual CTC checkpoint, trained `150,000` steps on `128` A100 GPUs with temperature sampling `alpha = beta = 0.5`, then fine-tuned for `5,000` steps on `4` A100 GPUs on `7,500 h` of high-quality NeMo ASR Set 3.0 data.
* **Reported accuracy (§6.1).** `6.32 %` average WER on the Hugging Face OpenASR leaderboard sets at `RTFx = 3,332.74`; `9.7 %` average over `24` languages (`11.52 / 9.78 / 7.83` on FLEURS / CoVoST2 / MLS). Those figures use the leaderboard normalizers; `open_asr_wer_pct` ([`asr_metrics.normalize_open_asr_words`](../python/ane_weights/asr_metrics.py)) is the column of this repository that is comparable to them.

### 6.2 Hierarchical $(\alpha, \beta)$ Data Balancing & the Cosine Schedule

**Two-tier temperature sampling (§3.3.1).** For corpus $c$ with $n(c)$ hours in language $l$ with $N_l = \sum_{c \in l} n(c)$ hours:

$$
w_c = \left(\frac{n(c)}{N_l}\right)^{\alpha}, \quad p_c = \frac{w_c}{\sum_{c' \in l} w_{c'}}, \qquad
w_l = \left(\frac{N_l}{N_{\text{total}}}\right)^{\beta}, \quad p_l = \frac{w_l}{\sum_{l'} w_{l'}}, \qquad
p_{c,l} = p_l \cdot p_c
$$

Corpora are balanced inside a language first and languages second, so a small corpus is not swamped before the cross-language step. An exponent of `1` samples by size and `0` uniformly. [`distill_ane.hierarchical_temperature_weights`](../python/ane_weights/distill_ane.py) implements exactly these equations (`test_hierarchical_temperature_weights_follow_the_paper_equations`).

**Cosine weight schedule (§4.3, Figure 7, Table 4).** Fine-tuning Canary-1B-v2 on `15k h` of clean data alone improved FLEURS (`11.03 % -> 8.69 %`) but made spontaneous speech worse: CoVoST2 WER rose from `8.31 %` to `10.33 %`, `2.02` points of forgetting. Moving the sampling weights from their start values (`alpha = 0.2`, `beta = 0.5`) to uniform along a cosine over the `10,000` fine-tuning steps kept the FLEURS gain (`8.40 %`) and held CoVoST2 at `8.85 %`, `1.5` points better than the abrupt switch; the authors found cosine more stable than linear or exponential schedules. [`cosine_curriculum_weights`](../python/ane_weights/distill_ane.py) is that schedule: `target + (start - target) * 0.5 * (1 + cos(pi * step / total_steps))`.

**How Stage 2 applies it.** The distillation corpus has one language and two acoustic strata: clean speech (with its concatenated pairs) and the `-52 dBFS` quiet copies (every second clip for `q4`, every fourth for `q8`). With `--curriculum cosine` (the default of `ane-weights distill-ane` and of the pipeline's Stage 2), the first epoch draws the strata with `hierarchical_temperature_weights({"speech": {"clean": n, "quiet": m}})` at `alpha = 0.2`, and the weights move to uniform along the cosine, reaching it in the last epoch. `stratified_epoch_indices` turns the weights into exact per-epoch quotas (largest remainder; an upsampled stratum repeats clips only after using all of them), so the epoch length and the learning-rate schedule are unchanged; each epoch's weights are recorded in the report's `history[].stratum_weights`. `--curriculum none` restores one pass over every item per epoch. The effect of the curriculum on a pipeline run has not been measured yet: the run in [§1](#measured-run-progression-pipeline_reportjson) predates it.

### 6.3 Noise Robustness & Per-Language Difficulty

**Table 6 (§6.1.3), LibriSpeech test-clean with MUSAN music and noise, WER %:**

| SNR (dB) | `100` | `50` | `25` | `10` | `5` | `0` | `-5` |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Parakeet-TDT-0.6B-v3 | `1.92` | `1.92` | `1.96` | `2.15` | `2.62` | `4.82` | `12.21` |
| Canary-1B-v2 (AED) | `2.18` | `2.16` | `2.01` | `2.29` | `2.80` | `5.08` | `19.38` |

The transducer is flat down to `25 dB` and about `37 %` (relative) better than the attention-encoder-decoder model at `-5 dB`; a transducer's alignment is monotonic by construction, cross-attention's is not. `ane-weights eval quality --snr-sweep` ([`eval/quality.py`](../python/ane_weights/eval/quality.py)) adds the categories `snr_25db`, `snr_10db`, `snr_5db`, `snr_0db` and `snr_m5db` (`SNRS_TABLE6`) to trace the same curve on device, and reports the pooled `<= 0 dB` WER as `severe_noise_norm_wer_pct`, the quantity the `StageFitness` axis of that name takes. The sweep mixes exact-SNR pink noise with `60 Hz` hum into `say` and LibriSpeech clips (`mix_at_snr`), not MUSAN, so its absolute numbers are not comparable to Table 6; stationary pink noise covers the whole speech band, which music and intermittent noise do not.

Measured 2026-12-08 on an M4 Max (`parakeet-coreml:q4`, v0.9.1 runtime, `7` clips and `131` normalized reference words per level, so one word is `0.76 %`):

| Normalized WER % | `25 dB` | `10 dB` | `5 dB` | `0 dB` | `-5 dB` | `severe_noise_norm_wer_pct` (`<= 0 dB`) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| batch | `0.00` | `0.76` | `3.05` | `12.21` | `63.36` | `37.79` |
| live | `0.00` | `3.05` | `7.63` | `22.14` | `71.76` | `46.95` |

The knee sits between `5` and `0 dB` as in Table 6, and the fall below it is far steeper in pink noise. Live decoding loses more than batch from `10 dB` down.

**Tables 11–13 (Appendix B), per-language WER % of Parakeet-TDT-0.6B-v3 on the six languages evaluated here:**

| Benchmark | `en` | `de` | `fr` | `es` | `it` | `nl` |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| FLEURS (Table 11) | `4.85` | `5.04` | `5.15` | `3.45` | `3.00` | `7.48` |
| MLS (Table 12) | — | — | `4.97` | `4.39` | `10.08` | `12.78` |
| CoVoST2 (Table 13) | `6.80` | `4.84` | `6.05` | `3.41` | `3.69` | `6.50` |

Italian spans `3.00 %` to `10.08 %` and Dutch `6.50 %` to `12.78 %` depending on the benchmark: for these two languages the corpus decides the number more than the model does. A two-sentence set of `16` or `17` words (one word = `6 %`) cannot place a system anywhere in that range, which is why [`eval/multilingual.py`](../python/ane_weights/eval/multilingual.py) now synthesizes at least four sentences per language (five or six for the non-English ones, `42` to `54` reference words), reports `wer_pct`, `norm_wer_pct` and `open_asr_wer_pct` with the `one_word_quantum_pct` and Wilson interval of each set, and tracks the retention of German `um` / `er` and Dutch `er`, words that are hesitations in the other languages. Even `54` words leave a 95 % interval some `10` to `20` points wide at these error rates; these sets detect regressions of several words, not leaderboard differences.

Measured 2026-12-08 (`parakeet-coreml:q4`, v0.9.1 runtime, macOS `say` voices; batch / live):

| Language | Reference words | `norm_wer_pct` | `open_asr_wer_pct` | Wilson 95 % of batch `norm_wer_pct` | Function-word retention |
| :--- | ---: | ---: | ---: | ---: | :--- |
| `en` | `42` | `0.00 / 0.00` | `0.00 / 0.00` | `[0.00, 8.38]` | — |
| `de` | `51` | `5.88 / 5.88` | `5.88 / 5.88` | `[2.02, 15.92]` | `um` / `er` `6/6`, `6/6` |
| `fr` | `53` | `3.77 / 16.98` | `3.51 / 15.79` | `[1.04, 12.75]` | — |
| `es` | `49` | `2.04 / 8.16` | `2.04 / 8.16` | `[0.36, 10.69]` | — |
| `it` | `51` | `5.88 / 15.69` | `5.88 / 15.69` | `[2.02, 15.92]` | — |
| `nl` | `54` | `1.85 / 11.11` | `1.82 / 10.91` | `[0.33, 9.77]` | `er` `3/3`, `2/3` |
| `de_en_codeswitch` | `18` | `27.78 / 38.89` | `27.78 / 38.89` | `[12.50, 50.87]` | — |

Two things the transcripts show that the rates do not. Six of the ten batch errors in the five non-English languages are number words written as digits (`um acht Uhr` -> `um 8 Uhr`, `à dix heures` -> `à 10h`): correct dictation output that no multilingual normalizer folds, here or on the leaderboard, so a sentence with a number costs one to three "errors" in every column. And the live errors cluster at clip onsets, where the first words come out in English (`Où est-ce que` -> `Who is est-ce que`, `Ik denk` -> `I denk`, `De coördinator` -> `The coördinator`); the one Dutch `er` lost in live mode is such a misrecognition (`er vorige week` -> `ervoor voor week`), not a word removed by the hesitation filter.

### 6.4 Long-Form Audio

Encoders trained on short utterances degrade beyond the lengths they saw (§6.4: "beyond the average training length (e.g., >40 seconds)"; its chunks are `30–40 s`). Two remedies exist:

* **Chunking with overlap and a merge (§6.4.1, Table 8).** Canary-1B-v2 cuts audio into `30–40 s` chunks that overlap by `1 s` and removes the duplicated text with a token-level longest common subsequence. Against sequential `30 s` chunks without overlap, WER fell from `15.61 %` to `13.93 %` on Earnings22 and from `16.62 %` to `10.12 %` on TAL: a cut through a word costs both chunks that word, and the overlap gives each a second hearing.
* **Local attention with a global token.** The NeMo post switches a full-attention FastConformer to `rel_pos_local_attn` with a `[128, 128]` context (`change_attention_model`) plus chunked subsampling, which fits up to `13 h` (0.6B, Table 2 of the post) in one pass on an A100 80GB; because the models were trained with global attention this "degrades their performance" unless they are fine-tuned, and a fine-tuned global token recovers more (Earnings22 `24.67 -> 20.44 -> 19.49`).

`ane-dictate` takes the first route, because the second needs a different compiled graph and a fine-tune: the ANE buckets are fixed at `T = 32 / 64 / 112` frames (`<= 8.96 s`), and the attention map of `T = 264` already falls off the SRAM cliff ([`docs/ane-hardware.md`](ane-hardware.md#attention-map-sram-residency-t--112-vs-t--264)). `Transcriber` ([`src/asr/transcriber.cpp`](../src/asr/transcriber.cpp)) and `transcribe_long` ([`src/asr/long_audio.cpp`](../src/asr/long_audio.cpp)) cut a recording at the quietest `100 ms` window near the `8.8 s` limit. The overlap is adaptive: a cut that lands in silence needs none, and only a cut through speech makes the next piece start `1.0 s` earlier (`Transcriber::piece_overlap`, `cut_needs_overlap`). The two hearings of that second are merged on words rather than tokens (`merge_overlap_words`): a word is an LCS anchor only if both pieces wrote it and their timestamps agree, each piece is believed on its own side of the seam between anchors, and an anchored word keeps the higher confidence of the two. Anchoring on timestamps is what a token-level LCS lacks: it cannot tell a repeated word ("very very") from one word heard twice. Furthermore, for Parakeet TDT backends, [`ParakeetBackend::resume`](../src/asr/parakeet/common.cpp) carries the `12.8 KB` 2-layer LSTM predictor state Markovianly across active-speech `1.0 s` overlaps (`predictor_state` + `DecodeStart` + `join_resumed`, anchored on the last spoken non-punctuation frame with a zero-ANE-cost CPU blank-lockout fallback to `merge_overlap_words`, and `cut_needs_overlap` requiring `>= 150 ms` of steady room floor before skipping overlap). `eval-stream` reports `valid_frames` and `bucket_frames` per clip, which `asr_metrics.summarize` aggregates into `padding_waste_pct`, the share of bucket frames that held padding.

**Controlled same-weights public-corpus verification ([`eval/corpus.py`](../python/ane_weights/eval/corpus.py), `ane-weights eval corpus`).** Using HTTP-Range Parquet streaming (`27` presets across LibriSpeech, MLS, FLEURS, VoxPopuli, Earnings22, and AMI) on identical `parakeet-coreml:q4` weights (`SHA-256` `333f31e8…` / `4018a6d9…`, M4 Max, `0` leaked fillers), cold-BOS piece framing + `1.0 s` overlap + warm TDT predictor seam handoff vs. the `v0.9.1` (`a69cd0e`) zero-overlap runtime measured:

| Corpus (`ane-weights eval corpus`) | Clips (`RefW`) | `v0.9.1` OpenASR WER | Upgraded OpenASR WER (`[Wilson 95%]`) | Paired $\Delta\text{WER}$ (`95% CI`) | `RTFx` |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `librispeech-clean` (`test`) | `200` (`4,564`) | `2.43%` | **`1.93%`** `[1.57, 2.37]` | **`-0.50 pp`** `[-1.25, +0.09]` | `314.3×` |
| `librispeech-other` (`test`) | `200` (`4,119`) | `4.93%` | **`4.05%`** `[3.49, 4.70]` | **`-0.87 pp`** `[-2.10, +0.03]` | `320.8×` |
| `mls-fr` French (`test`) | `100` (`3,825`) | `10.93%` | **`7.63%`** `[6.83, 8.52]` | **`-3.29 pp`** `[-6.34, -0.59]` | `330.4×` |
| `mls-es` Spanish (`test`) | `100` (`3,259`) | `3.84%` | **`2.24%`** `[1.79, 2.81]` | **`-1.60 pp`** `[-3.16, -0.22]` | `350.4×` |
| `mls-de` German (`test`) | `100` (`2,677`) | `6.99%` | **`6.24%`** `[5.38, 7.22]` | **`-0.75 pp`** `[-2.36, +0.23]` | `354.0×` |
| `mls-nl` Dutch (`test`) | `100` (`3,511`) | `14.92%` (`15.05%` norm) | `14.98%` (`15.05%` norm) | `+0.06 pp` (`+0.00 pp` norm) | `326.8×` |
| `mls-it` Italian (`test`) | `100` (`3,485`) | `12.31%` | `12.80%` `[11.73, 13.95]` | `+0.49 pp` `[-0.35, +1.58]` | `336.9×` |

### 6.5 Turkish (`tr`) Expansion Protocol (Roadmap, Not Run Here)

Turkish is not one of the `25` languages, and the deployed vocabulary cannot write it: of the `8,192` pieces in `tokenizer.vocab`, none contains `ğ`, `ı`, `ş` or `İ` (measured on the published `parakeet-tdt-0.6b-v3` vocabulary; `ö` is in `44` pieces, `ü` in `34`, `ç` in `6`). Nothing in the weight pipeline of this repository can add a language: it distills and calibrates a frozen function. The steps below are the training recipe the sources describe, written down so a fork is reproducible; none of it has been executed for this project.

1. **Tokenizer: retrain, do not freeze.** The Riva tutorial recommends keeping the pretrained tokenizer when the new data is small (`< 50 h`) and training a new one "if there's a change in vocab". Turkish is a change in vocabulary whatever the hours, so the frozen-tokenizer route is closed. Retrain the unified SentencePiece BPE at `8,192` pieces on text balanced across the `25` languages plus Turkish (§4.1), keeping the size so that `VOCAB = 8192`, `BLANK_ID` and the `8,198`-wide joint output of `python/ane_weights/types.py` stay valid. With a new vocabulary the prediction network's embedding and the joint output layer are trained anew (their rows are indexed by piece); the encoder weights carry over.
2. **Model: Hybrid Transducer-CTC.** Fine-tune with NeMo's `examples/asr/speech_to_text_finetune.py` and the config `conf/fastconformer/hybrid_transducer_ctc/fastconformer_hybrid_transducer_ctc_bpe` (`+init_from_pretrained_model=...`, new tokenizer directory), as in the tutorial. The auxiliary CTC head shares the encoder: per the tutorial it speeds up convergence, and it gives a frame-synchronous alignment for free. The paper's timestamp pipeline (§5.2) is exactly this: NeMo Forced Aligner runs Viterbi decoding over the log-probabilities of a `600M` Parakeet CTC model that shares the unified tokenizer. The CTC head is a training and alignment aid; only the TDT branch is exported.
3. **Data mix: cosine replay.** Start from the natural mix (Turkish dominant in the new data) and move the sampling weights along [`cosine_curriculum_weights`](../python/ane_weights/distill_ane.py) to `hierarchical_temperature_weights` over `EN / DE / FR / ES / IT / NL` and `TR`, so the six languages the product ships are replayed throughout (Table 4: fine-tuning on the new distribution alone cost `2.02` points on CoVoST2). Keep about `5 %` of each batch as empty-target non-speech (a choice of this protocol; the pre-training mix held `36k h` of `1.7M h`, about `2 %`, §3.2), so that fine-tuning does not unlearn silence, the regression Stage 4 exists to remove.
4. **Acceptance.** Convert the TDT branch to `model.safetensors` and run `ane-weights pipeline` unchanged. Add `tr` sentences to `LANGUAGE_PROMPTS`; the scorer is ready for them (`normalize_asr_words(language="tr")` keeps `ı ğ ş` and lower-cases `I -> ı`, `İ -> i`; `um` and `er` count as hesitations there). Tag the bundle's Turkish clips with `EvalClip.language = "tr"` so that `multilingual_norm_wer_pct` is measured and `GATE_CALIBRATION` refuses a head calibration that trades Turkish for English. A fork is accepted on `ane-weights eval quality --compare` against the stock model: no paired-bootstrap interval of the six shipped languages may lie above zero. The runtime needs `Language::tr` in the exhaustive `switch` of `is_hesitation` (`src/asr/parakeet/tdt_decoder.cpp`) and in the `lang` option.
5. **Export.** [`export/parakeet_coreml.py`](../export/parakeet_coreml.py) `--precision q4 --q4-policy hybrid --gptq` as for the published checkpoint; the encoder graph is unchanged, so the `3`-bucket bundle and its ANE plan carry over, and only `cpu_head.safetensors` and `tokenizer.vocab` differ in content.
