# Cohere Transcribe 2.0 (`cohere_asr_v2`) ANE Mixed-Precision & Gated Pipeline Architecture

This document specifies the first-principles integration of **`CohereLabs/cohere-transcribe-2.0`** (`2.0B`, Apache-2.0) and **`cohere-transcribe-2.0-nano`** (`0.45B`, Apache-2.0) across [`src/asr/cohere/`](../src/asr/cohere/), [`python/ane_weights/cohere/`](../python/ane_weights/cohere/), and [`export/cohere_coreml.py`](../export/cohere_coreml.py).

---

## 1. Deployed Mixed-Precision Layout (`3-Tier ANE` + `cohere_cpu_head_v2` Matrix8)

`CohereAsrV2ForConditionalGeneration` separates `~92%` of its parameters into a parallel `80 ms`-frame FastConformer encoder (`48L`, `d=1280` for `2.0B`; `24L`, `d=768` for `Nano`; `SwiGLU`, `RMSNorm`, per-head `q_norm`/`k_norm`, 1D `RoPE`) and `~8%` into an `8L`/`4L` `d=1024` GQA (`8Q/4KV`) decoder.

The deployed `v2` bundles (`SWIGLU_DOWN_GAUGE = 16.0` + `PW2_DOWN_GAUGE = 4.0` + exact FP16 RoPE tables) ship **zero dead `aux_ctc` weights** and **zero duplicate FP16 embeddings**:

| Subsystem (`python/ane_weights/cohere/spec.py`) | Precision Tier | Deployed `2.0B q4` / `2.0B q8` / `Nano q4` |
|---|---|---|
| `encoder` general body (`L1..L_{N-3}`) | **`W4_LUT`** (`group_size=32`, `enable_per_channel_scale=False`) / **`Q8_CHANNEL`** (`q8`) | `1,116.5 MiB` / `1,991.0 MiB` / `207.7 MiB` |
| `encoder` boundary (`L0, L_{N-2}, L_{N-1}`), `kurt >= 20`, rank-1 spikes (`fp8 < 150`) | **`Q8_CHANNEL`** | `34` ops / `34` ops / `23` ops |
| `encoder` massive-activation ops (`fp8 >= 1000`, or protected/`q8` ops with `fp8 >= 150`) | **`FP16`** | `15` ops / `23` ops / `7` ops |
| `RMSNorm`, `q_norm`/`k_norm`, BN-folded `depthwise_conv`, RoPE `cos_tbl`/`sin_tbl` | **`FP16`** (exact `const`) | Included above |
| `cpu_head.safetensors` (`cohere_cpu_head_v2`, `22`-token `SpecialEmbedTable`) | **Matrix8 (`I8`+`F32`)** + `F32` overrides (CPU Accelerate + NEON) | **`159.1 MiB`** / **`159.1 MiB`** / **`84.8 MiB`** *(-48% vs v1 F16)* |
| **Single-Bucket Jetsam Footprint (`T=112`, `0` CPU/GPU encoder ops)** | **ANE + NEON CPU head** | **`1,275.6 MiB`** *(≤ 1,280 MiB)* / **`2,150.1 MiB`** *(≤ 2,400 MiB)* / **`292.6 MiB`** *(≤ 330 MiB)* |

* **Mandatory `enable_per_channel_scale=False` ([`cohere_coreml.py`](../export/cohere_coreml.py)):** Setting it to `True` emits `constexpr_blockwise_shift_scale` ops that fall back `100%` to CPU (`0/24` ANE ops, `3×` larger, `7.9×` slower).

---

## 2. Apple Silicon ANE Hardware Laws & Numerical Invariants

1. **ANE `Q8` `×127` Fixed-Point MAC Saturation Law & M4 INT8 Ceiling (`build_encoder_q4_protection_plan`):**
   CoreML `OpLinearQuantizerConfig(dtype="int8")` accumulates unscaled integer products `q * x` (`×127`) inside the ANE MAC accumulator before post-MAC `* s_c` (`±32,768` sequential M2 bound; exact M4 Max INT8 MAC ceiling **`|q @ x| = 2,096,128 = 65,504 × 32`**; `22,644` peak `fp8_scale` on `2.0B L45.ff1.down` overflows naive uniform `Q8` to `cos = 0.8999`, `27.1%` WER). `build_encoder_q4_protection_plan` promotes ops with `fp8_scale >= 1000.0` (`COHERE_FP16_ANE_MAC_THRESHOLD`) or protected/`q8` ops with `fp8_scale >= 150.0` (`COHERE_Q8_MAX_SAFE_FP8_SCALE`) to `FP16`, while `excess_kurtosis >= 20.0`, isolated rank-1 spikes (`s_0^2 / ||W||_F^2 >= max(0.12, 3 · MP_edge)`), and boundary layers use `Q8` below `fp8_scale = 150`.
2. **ANE `Q8` `|x_j| < 4,096` (`2^12`) Input Pre-Scale Cliff & Exact `SWIGLU_DOWN_GAUGE = 16.0`:**
   Independent of the MAC sum ceiling, ANE's INT8 conv datapath applies a `2^4 = 16×` FP16 input pre-scale before the MAC (`4,094 × 16 = 65,504 = FP16_MAX`; `4,096 × 16 = 65,536 -> FP16 ±Inf`), so any SwiGLU intermediate `silu(g) * u >= 4,096` (peaking at `6,197.5` on `2.0B`) poisons every output channel to `±Inf`. Both MIL export and GPTQ-W4 calibration pre-scale `u` by `1/16 = 2^-4` before `silu(g) * u` and absorb `× 16` into `down_proj.weight` (leaving `down_proj.bias` unchanged, zero mantissa rounding), keeping `|mid| <= 4,094` up to `|silu(g) * u| <= 65,504` and finite up to `1,048,064` (`5,535 / 5,535` `100%` ANE ops across `3 × 16L`: `1,841 + 1,841 + 1,853`).
3. **Exact FP16 RoPE Table & Explicit Unprofiled `fp8_scales` Hygiene (`compress_cohere_encoder`, `resolve_encoder_op_fp8_scales`):**
   - `compress_cohere_encoder` uses `OptimizationConfig(global_config=None)` with an explicit allowlist of stage linear conv ops (`l{i}_{suffix}`), preventing CoreML's `weight_threshold = 2048` pass from silently INT8-quantizing RoPE `cos_tbl`/`sin_tbl` (`[1, 1, 80, 112] = 8,960` elements, `mul_*_y_0`), depthwise convs (`l{i}_dw`), or RMSNorm gammas — enforced fail-closed by `audit_compressed_encoder_mil` and `verify_cohere_bundle`.
   - Upstream Cohere `fp8_scales.safetensors` profiles `7/8` fused MIL ops per layer (`432` keys across `48L`, `216` across `24L`) and omits `conv.pointwise_conv2` (`pw2`). `resolve_encoder_op_fp8_scales` tracks unprofiled `pw2` ops explicitly as `None` (never fabricating `0.0`), fails loudly on any missing required or partially profiled fused op (`gate_proj` without `up_proj`), and pairs with **`PW2_DOWN_GAUGE = 4.0`** (`silu(dw) * 0.25` -> `pw2.weight * 4`, bias unscaled, zero FP16 mantissa rounding, `max |W'_pw2| = 45.5` on Nano and `2.16` on `2.0B`) to lift both ANE Q8 per-element input (`4,096 -> 16,384`) and running INT8 MAC (`fp8 < 150 -> 600`) headroom by `4×`.
4. **Residual-Stream Exponent Gauge (`cohere_ane_residual_scale` & `ane_rmsnorm_exponent_gauge`):**
   - **`Nano` (`24L`):** Keeps `res_scale = 64.0`, lifting `rms_norm_eps = 2^-32` to `2^-20` inside FP16 normal range with zero mantissa rounding.
   - **`2.0B` (`48L`):** Unscaled sink frames reach `|h| ≈ 6,740`, overflowing `FP16_MAX = 65,504` under `res_scale = 8.0` or `64.0`. `cohere_ane_residual_scale` caps `48L` models at **`res_scale = 2.0`** paired with peak-guarded `mil_rmsnorm` (`guard = max(0.25 * peak, 1.0)`), keeping Stage 2 overflow-free (`ANE cos = 0.99965`).
5. **Exact `≤ 16×` Q/K Subnormal Lift (`qk_subnormal_lift_scale`):**
   Lifts small Q/K projection weights before `q_norm`/`k_norm` by a power-of-two factor strictly capped at `16×` (never `32×`, keeping worst-case `q^2` sums below `32,768`).
6. **Deterministic 6-Token Control Prefix & Untrained Token Ban (`PromptSpec`):**
   `["▁", "<|startofcontext|>", "<|startoftranscript|>", "<|pnc|>", "<|clean|>" | "<|verbatim|>", "<|lang|>" | "<|unklang|>"]`.
   `<|nopnc|>` and `<|nospeech|>` sit at the untrained init floor (`cos +0.86–0.88` to unused `<|spltoken*|>` rows), so `punctuate=False` fails loudly in both Python and C++. `<|unklang|>` routes via `dec.0.self_norm` RMSNorm and is preserved in `SpecialEmbedTable`.

---

## 3. Five Mechanical Promotion Gates & `ane-weights cohere-pipeline`

All Cohere re-exports run through [`ane-weights cohere-pipeline`](../python/ane_weights/cohere/pipeline.py) (`CoherePipelineFSM`), staging into a temp directory and atomically promoting `--out` only when all five gates pass:

1. **Immutable Stock Gate (`inspect_cohere_checkpoint`):** Refuses derived checkpoints; resolves `model.stock.safetensors`.
2. **Control-Token Vitality Gate (`validate_control_token_vitality`):** Fails if any of the 20 trained control/language tokens falls below `0.5×` median vocab norm or aligns (`cos > 0.50`) with unused `<|spltoken*|>` rows.
3. **Outlier / Key-Match / Rank-1 Protection Gate (`build_encoder_q4_protection_plan`):** Fails if `fp8_scales.safetensors` has `0` matches or missing required / partial fused ops, tracks unprofiled `pw2` as `None`, and enforces the §2 `FP16`/`Q8` MAC law (`validate_encoder_op_precision_tiers`).
4. **Direct MIL / Allowlist / `100%` ANE & Jetsam Byte Budget Gates (`verify_cohere_bundle`, `expected_cpu_head_v2_keys`, `inspect_compute_plan`, `validate_bundle_jetsam_budget`):** Audits exported `.mlmodelc` stages directly from `model.mil` + `weights/weight.bin` (requiring `SWIGLU_DOWN_GAUGE = 16.0`, `PW2_DOWN_GAUGE = 4.0`, peak-guarded `RMSNorm`, zero quantized non-layer/RoPE constants, symmetric Q8 scales), rejects extra/missing `cpu_head.safetensors` tensors or CPU/GPU CoreML fallbacks, and enforces the `1,280 MiB` (`2.0B q4`) / `2,400 MiB` (`2.0B q8`) / `330 MiB` (`Nano q4`) / `520 MiB` (`Nano q8`) budgets.
5. **Memory, Zero-Alloc Scratch & Statistical Non-Inferiority Gates (`tests/unit/cohere_core_test.cpp`, `eval compare --gate`, `bench/latency.py --baseline`):** Asserts `CohereDecoder::total_weight_bytes() <= 1.15 × quantized_weight_bytes()`, zero scratch reallocation across `decode()`, and paired-bootstrap BCa TOST (`norm_wer_pct`, protected slices, `aligned_punct_f1_pct`, `ECE`, live `mean`/`p90` lag, `0` non-speech hallucinations) + latency gating when baselines are supplied.

```sh
# Download pre-compiled SHA-256-verified bundles:
ane-dictate download --model cohere        # 2.0B Q8 (Mac optimal)
ane-dictate download --model cohere-q4     # 2.0B Q4 (compact / iOS-parity)
ane-dictate download --model cohere-nano   # 0.45B Nano Q4 (fast / low-RAM)

# Fast audit only (1–6 s, no CoreML compile):
uv run ane-weights cohere-pipeline --model <source-cohere-dir> --dry-run

# Direct MIL + MILBlob v2 + SHA-256 verification of an exported bundle:
uv run ane-weights cohere-pipeline verify --bundle <path/to/coreml_q8>

# Full gated rebuild + atomic promotion:
uv run ane-weights cohere-pipeline \
  --model <source-cohere-dir> \
  --buckets 112 \
  --eval-stream ./build/eval-stream \
  --bench-bin ./build/ane-dictate \
  --baseline-quality-json base_quality.json \
  --baseline-bench-json base_bench.json
```

---

## 4. Measured Hardware Results (`v2`, 2026-12-12)

### 4.1 Bundle Footprint, ANE Placement & Latency

| Platform & Model | Single-Bucket Footprint | `cpu_head_v2` | ANE Ops (`MLComputePlan`) | Warm Load | Inference Latency & M4 ANE Stress Verification |
|---|---:|---:|---:|---:|---|
| **M4 Max — `cohere-nano` `q4` `v2`** (`24L`, `FP16=7`, `Q8=23`, `W4=162`) | `292.6 MiB` | `84.8 MiB` | **`2,312 / 2,312`** (`100%`) | `124 ms` | `short_en` **`19.70 ms`**, `long_en` **`45.00 ms`** (`398.4×` RTFx), `Peak 52–63 MB`; `eval_quality_v1` `6.38%` OpenASR WER (`N = 1,301`) |
| **M4 Max — `cohere-nano` `q8` `v2`** (`24L`, `FP16=12`, `Q8=180`) | `445.3 MiB` | ↓ | **`2,312 / 2,312`** (`100%`) | `126 ms` | `short_en` **`19.40 ms`**, `long_en` **`44.40 ms`** (`403.8×` RTFx), `Peak 50–66 MB` (`-73%` vs `v1`); `eval_quality_v1` `6.46%` OpenASR WER (`N = 1,301`) |
| **M4 Max — `cohere` `2.0B q4` `v2`** (`48L`, `3×16L`, `FP16=15`, `Q8=34`) | `1,275.6 MiB` | `159.1 MiB` | **`5,535 / 5,535`** (`100%`) | `194 ms` | `short_en` `99.3 ms`, `long_en` `295.2 ms`, `Peak 287 MB`; 3-stage ANE median `38.50 ms` (`12.89/12.81/12.80 ms`), **`0` Inf / `0` NaN** (`5` stress clips / `9` chunks) |
| **M4 Max — `cohere` `2.0B q8` `v2`** (`48L`, `3×16L`, `FP16=23`, `Q8=34`, Mac optimal) | `2,150.1 MiB` | ↓ | **`5,535 / 5,535`** (`100%`) | `192 ms` | `short_en` **`64.85 ms`** (`2.4×` NEON dec), `long_en` `290.5 ms`, `Peak 282 MB`; 3-stage ANE median **`38.03 ms`** (`12.75/12.61/12.68 ms`), **`0` Inf / `0` NaN** (`5` stress clips / `9` chunks) |
| **iPhone 14 Pro Max (`A16`) — `cohere` `2.0B q4` `v2`** | `1,275.6 MiB` | ↓ | **`5,535 / 5,535`** (`100%` ANE) | **`412.7 ms`** | `5.855 s` clip in **`149.98 ms`** (**`39.0×`** RTFx: frontend `6.75 ms`, 3-stage ANE `56.13 ms`, NEON INT8 dec `87.11 ms`; `0.0%` WER at `N = 17`, `0` Jetsam crashes) |

### 4.2 Freshly Verified `v2` Quality & Paired-Bootstrap 95% BCa Comparisons (`batch`)

#### `eval_quality_v1 --snr-sweep` (`67` speech + `2` non-speech clips, `N = 1,301` ref words, `0` non-speech insertions)

| Configuration | Raw `wer_pct` | `norm_wer_pct` | `open_asr_wer_pct` | `clean_human` Norm (`N = 200`) | SNR `25 / 10 / 5 / 0 / -5 dB` Norm (`N = 131`/lvl) | `ECE` | `RTFx` |
|---|---:|---:|---:|---:|---|---:|---:|
| **`cohere-coreml` `2.0B q8_v2`** | **`5.76%`** | **`4.30%`** | **`4.30%`** | **`1.50%`** | `0.00 / 0.00 / 0.76 / 3.82 / 35.11%` *(sev. `19.47%`)* | `0.020` | `103.8` |
| **`cohere-coreml` `2.0B q4_v2`** | **`6.23%`** | **`4.77%`** | **`4.77%`** | **`2.50%`** | `0.00 / 0.76 / 0.76 / 5.34 / 34.35%` *(sev. `19.85%`)* | `0.022` | `100.6` |
| **`cohere-coreml` `Nano q8_v2`** (`--lang en`) | **`7.92%`** | **`6.46%`** | **`6.46%`** | **`4.50%`** | `0.00 / 1.53 / 1.53 / 8.40 / 42.75%` *(sev. `25.57%`)* | `0.037` | `336.1` |
| **`cohere-coreml` `Nano q4_v2`** (`--lang en`) | **`7.84%`** | **`6.38%`** | **`6.38%`** | **`5.00%`** | `0.76 / 1.53 / 2.29 / 6.87 / 41.22%` *(sev. `24.05%`)* | `0.035` | `348.0` |

#### `locked_human_mde050_v1_strat600` (`598` multilingual clips `de/en/es/fr/it/nl` + `de+en`, `5,658.6 s`, `N_raw = 11,763`, `N_norm = 11,785`, `N_open_asr = 11,949`)

| Configuration | Raw `wer_pct` (`N = 11,763`) | `norm_wer_pct` (`N = 11,785`) | `open_asr_wer_pct` (`N = 11,949`, `[Wilson 95%]`) | `Aligned Punct F1` | `Question F1` | `ECE` | `RTFx` |
|---|---:|---:|---:|---:|---:|---:|---:|
| **`cohere-coreml` `2.0B q8_v2`** | **`5.04%`** | **`4.90%`** | **`4.75%`** `[4.38, 5.14]` | `80.2%` | `85.7%` | `0.024` | `91.2` |
| **`cohere-coreml` `2.0B q4_v2`** | **`5.09%`** | **`4.92%`** | **`4.76%`** `[4.39, 5.16]` | `80.1%` | `85.3%` | `0.024` | `84.6` |

#### Paired-Bootstrap 95% BCa Gate Summary (`ane-weights eval compare`, `10,000` resamples, `margin = 0.50 pp`)

| Comparison (Baseline -> Candidate) | Suite (`N_norm`) | $\Delta$ Raw WER (`95% BCa`) | $\Delta$ Norm WER (`95% BCa`) | $\Delta$ OpenASR WER (`95% BCa`) | Paired Sign-Flip $p$ | TOST Gate |
|---|---|---:|---:|---:|---:|---|
| `q4_stock -> q4_v2` | `eval_quality_v1` (`1,301`) | `-0.08 pp` `[-0.40, 0.00]` | `-0.08 pp` `[-0.40, 0.00]` | `-0.08 pp` `[-0.40, 0.00]` | `1.000` | **PASS** (`p = 7.47e-15`) |
| `q8_fixed -> q8_v2` | `eval_quality_v1` (`1,301`) | `+0.08 pp` `[0.00, +0.46]` | `+0.08 pp` `[0.00, +0.42]` | `+0.08 pp` `[0.00, +0.44]` | `1.000` | **PASS** (`p = 2.19e-8`) |
| `q4_v2 -> q8_v2` | `eval_quality_v1` (`1,301`) | `-0.46 pp` `[-0.99, 0.00]` | `-0.46 pp` `[-0.99, 0.00]` | `-0.46 pp` `[-1.00, 0.00]` | `0.148` | **PASS** (`p = 4.83e-5`) |
| `q4_stock -> q4_v2` | `locked_strat600` (`11,785`) | `0.00 pp` `[0.00, 0.00]` | `0.00 pp` `[0.00, 0.00]` | `0.00 pp` `[0.00, 0.00]` | `1.000` | **PASS** (`598/598` ties) |
| `q8_fixed -> q8_v2` | `locked_strat600` (`11,785`) | `-0.03 pp` `[-0.09, +0.01]` | `-0.03 pp` `[-0.09, +0.01]` | `-0.02 pp` `[-0.08, +0.02]` | `0.500` | **PASS** (`p = 9.35e-124`) |
| `q4_v2 -> q8_v2` | `locked_strat600` (`11,785`) | `-0.05 pp` `[-0.22, +0.13]` | `-0.03 pp` `[-0.18, +0.15]` | `-0.02 pp` `[-0.16, +0.16]` | `0.842` | **PASS** (`p = 1.17e-10`) |
