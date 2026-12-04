# Parakeet TDT Weight-Optimization Pipeline (`ane_weights`)

This document specifies the offline, stage-gated weight-optimization and quantization pipeline in [`python/ane_weights/pipeline.py`](../python/ane_weights/pipeline.py) (`ane-weights pipeline`) that converts a stock Parakeet TDT 0.6B v3 checkpoint into ANE-calibrated checkpoints and dual CoreML (`q8` / `q4`) bundles. For the underlying M2/M4 fixed-point MAC accumulator (`±32,768` sticky-`Inf`), Q8 pre-scale arithmetic, and activation LUT hardware model, see [`docs/ane-hardware.md`](ane-hardware.md).

---

## 1. Stage-Gated State Machine, Fitness & Rollback Rules

`run_finetune_pipeline` ([`pipeline.py`](../python/ane_weights/pipeline.py)) advances a single immutable accepted state `_Accepted(weights, fitness, ln_guard, alpha_l0)` through Stages 0–5. Each step constructs a candidate from the currently accepted checkpoint, evaluates it on a deterministic held-out bundle (`build_eval_bundle`), and either promotes it (`KEPT`) or discards it (`ROLLED_BACK`).

### Source Hygiene & Disjoint Data Splits

* **Stock-source verification (`inspect_source`):** Refuses modified inputs (`DirtySourceError`) unless `--allow-dirty-src` is set, checking three signals: a matching `output_sha256` in `patch_manifest.json`, `<blank>` logit bias drifting more than `1e-4` from `STOCK_BLANK_BIAS = 1.7406954765319824` (`joint.joint_net.2.bias[8192]`), or zeroed column means in `encoder.pre_encode.out.weight` (`center_residual_nullspace` signature).
* **Evaluation bundle (`build_eval_bundle`):** `36` speech clips (`12` `librispeech_human` + `24` `neural_tts_test` Kokoro-82M), `8` quiet speech copies (`-52 dBFS`), `46` non-speech clips (empty-reference `neural_tts_test` + odd-indexed `calib_nonspeech_wide` + acoustic trigger bank in `0.80 s` cold windows, seed `4242`), and `stress` clips (`0 dBFS` speech/impulse).
* **Disjoint gauge/calibration splits:** Residual statistics (`build_gauge_clips`), breath-subspace collection (`cached_speech_wavs`), and CMA-ES calibration (`real_pipeline_ops`) use `neural_tts_train`, even-indexed `calib_nonspeech_wide`, and separate trigger seeds (`42` / `123`).

### Scalar Composite Fitness & Gate Tolerances

Every `StageFitness` evaluation computes a non-negative loss and maps it to `(0, 100]` (`100 / (1 + composite_loss)`):

$$
\begin{aligned}
\text{composite\_loss} &= 1.0 \cdot \text{live\_norm\_wer\_pct} + 0.5 \cdot \text{batch\_norm\_wer\_pct} + 1.5 \cdot \text{quiet\_norm\_wer\_pct} \\
&\quad + 0.20 \cdot \max(0, 100 - \text{punct\_f1}) + 5.0 \cdot \text{nonspeech\_tokens} + 2.0 \cdot \text{filler\_words} \\
&\quad + 1000.0 \cdot \text{sticky\_inf\_count} \; \big[+ 2.0 \cdot \max(0, \text{mean\_lag\_s} - 0.65)\big]
\end{aligned}
$$

The lag penalty applies only when `eval-stream` measures commit lag (`mean_lag_s` is `None` in MLX evaluation, where `live_norm_wer_pct` repeats `batch_norm_wer_pct`). Fitness values are only compared within the same backend (`mlx` vs. `eval-stream`).

| Gate | Stage | Fitness Tolerance | Max Loss Increase | Hard Invariants (`decide`) |
| :--- | :--- | :--- | :--- | :--- |
| `GATE_PRE_CANONICALIZE` | Stage 1 | `1e-6` | `inf` | `sticky_inf_count == 0` |
| `GATE_POST_DISTILL` | Stage 3 | `0.05` | `1.0` | `sticky_inf_count == 0` (both fitness and loss bounds must hold) |
| `GATE_CALIBRATION` | Stage 4 | `strict` (`>`) | — | `sticky_inf_count == 0`, no `nonspeech_tokens` increase, no `quiet_norm_wer_pct` increase |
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
3. **CoreML MLProgram Export & `eval-stream` Verification:** Both `q8` and `q4` bundles (`encoder_t32.mlmodelc`, `encoder_t112.mlmodelc`, `cpu_head.safetensors`) are compiled with `--fast-ane --gptq` (`ln_guard = "all"`), removing `common::fuse_conv_scale` so `DW_CONV_PRESCALE = 0.125` + `_sc` restore stays intact. `MLComputePlan` confirms **`1,729 / 1,729` ANE ops** (`0` CPU, `0` GPU) on both buckets (`657.7 MB` / `665.6 MB` for `q8`; `426.5 MB` / `434.4 MB` for `q4`), lifting end-to-end `eval-stream` fitness from the `0.30` (`0.2980`) baseline to **`7.38`** (`7.3799`) on `q8` and **`7.52`** (`7.5228`) on `q4` with `0` non-speech tokens, `0` filler words, and `0` sticky-`Inf` events.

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
* **`vocab.txt` is unused:** `vocab.txt` (`7,918` WordPiece-style lines such as `##en`, `s`, `d`, `##er` matching indices `274..8191`) is **not read anywhere** in C++ runtime, CoreML export, or Python `ane_weights` tooling. `ane-dictate download` ([`src/cli/download.cpp`](../src/cli/download.cpp)) fetches only `model.safetensors` and `tokenizer.vocab`, and `COMPANION_FILES` in `safetensors_io.py` carries only `("config.json", "tokenizer.vocab", "tokenizer.model")`.

---

## 4. Runtime Hotword Shallow Fusion & Offline Vocabulary Learning

Domain terms, proper nouns, and hyphenated/cased identifiers are supported without modifying encoder weights via [`src/asr/parakeet/hotwords.{hpp,cpp}`](../src/asr/parakeet/hotwords.cpp) and [`python/ane_weights/vocab_learn.py`](../python/ane_weights/vocab_learn.py):

* **Zero-allocation BPE trie (`HotwordTrie`):** User `hotwords` (`vocab.json` or plain-text `vocab.txt`) are BPE-encoded against `tokenizer.vocab` (exact, lowercase, title-case, and capitalized-words variants) and compiled into a flat array-backed Aho-Corasick trie (`Node`/`Edge`) with failure links and clamped token boosts (`[0, 6]`). At decode time (`tdt_decoder.cpp`), boosts only fire when `<blank>` logit symmetry confirms acoustic plausibility (`-6.0` / `-8.0` logit gates), preventing forced hallucinations on silence or clean speech.
* **Canonical replacements & live reload:** Multi-word case-insensitive `spoken -> replacement` rules normalize output forms (e.g., `"ane dictate" -> "ane-dictate"`). macOS auto-discovers `$XDG_CONFIG_HOME/ane-dictate/vocab.{json,txt}` or `~/.config/ane-dictate/vocab.{json,txt}` and hot-reloads via `ane-dictate reload-vocab` / `RELOAD_VOCAB`; iOS persists rules to `Documents/vocab.json` via `VocabEditorSheet`.
* **Offline learner (`ane-weights vocab learn`) & eval:** Supports `heuristic`, `claude`, `ollama`, and `auto` backends over transcript logs, evaluated alongside multilingual regression testing (`ane-weights eval multilingual`). Applying `--vocab` raised domain jargon recall from `25.0%` (`4/16`) to **`62.5%` (`10/16`) batch** (`norm_wer 52.38% -> 26.19%`) and **`56.25%` (`9/16`) live** (`norm_wer 59.52% -> 42.86%`), with `0.0%` clean WER and `0` false jargon/silence insertions.
