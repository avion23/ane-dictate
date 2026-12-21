# Cohere Transcribe 2.0 (`cohere_asr_v2`) ANE Mixed-Precision & Gated Pipeline Architecture

This document specifies the first-principles integration of **`CohereLabs/cohere-transcribe-2.0`** (`2.0B`, Apache-2.0) across [`src/asr/cohere/`](../src/asr/cohere/), [`python/ane_weights/cohere/`](../python/ane_weights/cohere/), and [`export/cohere_coreml.py`](../export/cohere_coreml.py).

---

## 1. Deployed Mixed-Precision Layout (`3-Tier ANE` + `cohere_cpu_head_v2/v3` NEON Decoder)

`CohereAsrV2ForConditionalGeneration` separates `~92%` of its parameters into a parallel `80 ms`-frame FastConformer encoder (`48L`, `d=1280`; `SwiGLU`, `RMSNorm`, per-head `q_norm`/`k_norm`, 1D `RoPE`) and `~8%` into an `8L` `d=1024` GQA (`8Q/4KV`) decoder.

The unified shipped bundle (`coreml_q4`, shared across macOS and iOS; separate `coreml_q8` bundle shipping was retired) uses `SWIGLU_DOWN_GAUGE = 16.0` + `PW2_DOWN_GAUGE = 4.0` + exact FP16 RoPE tables, keeps internal 3-tier op-level `FP16`/`Q8_CHANNEL`/`W4_LUT` protection, and ships **zero dead `aux_ctc` weights** and **zero duplicate FP16 embeddings**. With `--buckets 32,112 --multifunction --decoder-q4` (macOS 15+ / iOS 18+), all three encoder stages share `1×` weights across both `T=32` and `T=112` via CoreML `MultiFunctionDescriptor`, and decoder layer weights pack into zero-`vsub` block-64 `Q4_b64` (`Matrix4`, `cohere_cpu_head_v3`) while keeping `dec.lm_head` at `Matrix8` and `SpecialEmbedTable` in exact `FP32`:

| Subsystem (`python/ane_weights/cohere/spec.py`) | Precision Tier | Deployed `2.0B q4` (`v2` `T=112` / `v3` MultiFunction `T=32+112`) |
|---|---|---|
| `encoder` general body (`L1..L_{N-3}`) | **`W4_LUT`** (`group_size=32`, `enable_per_channel_scale=False`) | `1,116.5 MiB` (`T=112`) / **`1,118.4 MiB`** (`T=32+112` shared, `335` ops) |
| `encoder` boundary (`L0, L_{N-2}, L_{N-1}`), `kurt >= 20`, rank-1 spikes (`fp8 < 150`) | **`Q8_CHANNEL`** (internal op-level INT8) | `34` ops |
| `encoder` massive-activation ops (`fp8 >= 1000`, or protected ops with `fp8 >= 150`) | **`FP16`** | `15` ops |
| `RMSNorm`, `q_norm`/`k_norm`, BN-folded `depthwise_conv`, RoPE `cos_tbl`/`sin_tbl` | **`FP16`** (exact `const`) | Included above |
| `cpu_head.safetensors` (`v2` Matrix8 / **`v3` `Q4_b64` Matrix4** + `Matrix8` `lm_head` + `22`-token `FP32` `SpecialEmbedTable`) | NEON `vdotq_s32` (zero-`vsub` `Q4_b64` + zero-spill `4×4` `I8`) | `159.1 MiB` (`v2`) / **`96.8 MiB`** (`v3`, *-39.2%*) |
| **Bundle Jetsam Footprint (`0` CPU/GPU encoder ops)** | **ANE + NEON CPU head** | `1,275.6 MiB` (`v2` single-bucket) / **`1,215.2 MiB`** (`v3` dual-bucket `T=32+112`, *≤ 1,280 MiB*) |

* **Mandatory `enable_per_channel_scale=False` ([`cohere_coreml.py`](../export/cohere_coreml.py)):** Setting it to `True` emits `constexpr_blockwise_shift_scale` ops that fall back `100%` to CPU (`0/24` ANE ops, `3×` larger, `7.9×` slower).

### 1.1 Runtime Memory, Cache-Line Alignment & iOS MultiFunction Isolation

- **iOS Dual-Bucket Gate & Isolated E5RT Caches (`75d73b1`, `b662747`, [`e5rt_cache.hpp`](../src/asr/cohere/e5rt_cache.hpp), [`cohere_coreml.mm`](../src/asr/cohere/cohere_coreml.mm)):**
  - `e5rt::should_enable_ios_small_bucket` enables secondary `t32` loading on iOS only for shared-weight MultiFunction stages when `os_proc_available_memory() >= 512 MiB`, falling back to `t112`-only on low-RAM extensions and never double-loading legacy separate-weight `_t32.mlmodelc` bundles (`dictate_load_info_c::has_t32_bucket` reports the actually loaded `small_` bucket).
  - `stage_cache_fingerprint(..., function_name)` isolates `t32` and `t112` E5RT warm stamps (`kDefaultMaxWarmStampFiles = 8`), `is_coherent_warm_cache` requires `>= 6` E5 entries for dual-bucket vs `>= 3` for `t112`-only, and `prune_sibling_cache_files` retains up to `8` (`kDefaultMaxPlanCacheFiles = 8`) sibling `ane-dictate-plan-*.cache` files.
  - `ensure_e5_vault_root_dir` persists `dev.anedictate.e5vault` inside the configured App Group container (`AneDictateAppGroup` `Info.plist` key, falling back to `NSApplicationSupportDirectory`).
  - `ScratchShareGuard` (`src/asr/cohere/cohere_cpu.hpp`, `cohere_cpu.cpp`, `cohere_coreml.mm`) aliases `CohereSubsampling::Scratch::{a, block}` with `CohereDecoder::Scratch::{self_k, self_v}` via `O(1)` RAII `std::swap` during disjoint CPU frontend execution; below `128 MiB` available RAM on iOS devices, `CohereDecoder` caps `tok_per_frame_cap = 2` (vs `4`) and `MappedFile::advise_willneed()` replaces eager `prefault_pages()`.
- **Apple Silicon `128 B` Alignment & Fused NEON Decode Kernels (`a1266eb`, [`int8_gemv.cpp`](../src/asr/int8_gemv.cpp), [`cohere_cpu.cpp`](../src/asr/cohere/cohere_cpu.cpp)):**
  - Cross-thread atomics and worker/stack hot buffers enforce `alignas(128)` cache-line isolation across `LaneTeam`, `dictate_engine_c`, `dictate_poll_gate_c`, `HotkeyMailbox`, `EngineActor`, and `cohere_cpu.cpp`.
  - `LaneTeam` (`src/asr/lane_team.cpp`) uses a single `n_lanes_` (`perf_lanes()` clamped `1..8`: all P-cores on multi-cluster M-series, P+E cores on 2P+4E iPhones), with `static_gemv_` (`is_homogeneous_pcore_team(n_lanes_)`) choosing contiguous static slices on homogeneous P-core M-series vs work-stealing on P+E iPhones.
  - `gemm4_batch_blk` tiles 4-bit batch blocks inside the `128 KiB` P-core L1D (`60` at `cols=1280` vs `48` for INT8), `quantize_block64_regs` keeps full 64-element RMSNorm/SwiGLU blocks in NEON registers without stack roundtrips, `rmsnorm_and_rope_vec` fuses per-head norm + 1D half-split RoPE in a single pass, `attn_scores_gqa2_neon` / `weighted_sum_gqa2_neon` pair GQA-2 self-attention heads per K/V row load, and `summarize_logits_neon` combines 16-wide top-1/top-2 with tail-pruned (`diff > -22.f`) `fast_exp_nonpos_f32x4` partition sums.

---

## 2. Apple Silicon ANE Hardware Laws & Numerical Invariants

1. **ANE `Q8` `×127` Fixed-Point MAC Saturation Law & M4 INT8 Ceiling (`build_encoder_q4_protection_plan`):**
   CoreML `OpLinearQuantizerConfig(dtype="int8")` accumulates unscaled integer products `q * x` (`×127`) inside the ANE MAC accumulator before post-MAC `* s_c` (`±32,768` sequential M2 bound; exact M4 Max INT8 MAC ceiling **`|q @ x| = 2,096,128 = 65,504 × 32`**; `22,644` peak `fp8_scale` on `2.0B L45.ff1.down` overflows naive uniform `Q8` to `cos = 0.8999`, `27.1%` WER). `build_encoder_q4_protection_plan` promotes ops with `fp8_scale >= 1000.0` (`COHERE_FP16_ANE_MAC_THRESHOLD`) or protected/`q8` ops with `fp8_scale >= 150.0` (`COHERE_Q8_MAX_SAFE_FP8_SCALE`) to `FP16`, while `excess_kurtosis >= 20.0`, isolated rank-1 spikes (`s_0^2 / ||W||_F^2 >= max(0.12, 3 · MP_edge)`), and boundary layers use `Q8` below `fp8_scale = 150`.
2. **ANE `Q8` `|x_j| < 4,096` (`2^12`) Input Pre-Scale Cliff & Exact `SWIGLU_DOWN_GAUGE = 16.0`:**
   Independent of the MAC sum ceiling, ANE's INT8 conv datapath applies a `2^4 = 16×` FP16 input pre-scale before the MAC (`4,094 × 16 = 65,504 = FP16_MAX`; `4,096 × 16 = 65,536 -> FP16 ±Inf`), so any SwiGLU intermediate `silu(g) * u >= 4,096` (peaking at `6,197.5` on `2.0B`) poisons every output channel to `±Inf`. Both MIL export and GPTQ-W4 calibration pre-scale `u` by `1/16 = 2^-4` before `silu(g) * u` and absorb `× 16` into `down_proj.weight` (leaving `down_proj.bias` unchanged, zero mantissa rounding), keeping `|mid| <= 4,094` up to `|silu(g) * u| <= 65,504` and finite up to `1,048,064` (`5,583 / 5,583` `100%` ANE ops across `3 × 16L` with `PW2_DOWN_GAUGE = 4.0`: `1,857 + 1,857 + 1,869`).
3. **Exact FP16 RoPE Table & Explicit Unprofiled `fp8_scales` Hygiene (`compress_cohere_encoder`, `resolve_encoder_op_fp8_scales`):**
   - `compress_cohere_encoder` uses `OptimizationConfig(global_config=None)` with an explicit allowlist of stage linear conv ops (`l{i}_{suffix}`), preventing CoreML's `weight_threshold = 2048` pass from silently INT8-quantizing RoPE `cos_tbl`/`sin_tbl` (`[1, 1, 80, 112] = 8,960` elements, `mul_*_y_0`), depthwise convs (`l{i}_dw`), or RMSNorm gammas — enforced fail-closed by `audit_compressed_encoder_mil` and `verify_cohere_bundle`.
   - Upstream Cohere `fp8_scales.safetensors` profiles `7/8` fused MIL ops per layer (`432` keys across `48L`) and omits `conv.pointwise_conv2` (`pw2`). `resolve_encoder_op_fp8_scales` tracks unprofiled `pw2` ops explicitly as `None` (never fabricating `0.0`), fails loudly on any missing required or partially profiled fused op (`gate_proj` without `up_proj`), and pairs with **`PW2_DOWN_GAUGE = 4.0`** (`silu(dw) * 0.25` -> `pw2.weight * 4`, bias unscaled, zero FP16 mantissa rounding, `max |W'_pw2| = 2.16` on `2.0B`) to lift both ANE Q8 per-element input (`4,096 -> 16,384`) and running INT8 MAC (`fp8 < 150 -> 600`) headroom by `4×`.
4. **Residual-Stream Exponent Gauge (`cohere_ane_residual_scale` & `ane_rmsnorm_exponent_gauge`):**
   - **`2.0B` (`48L`):** Unscaled sink frames reach `|h| ≈ 6,740`, overflowing `FP16_MAX = 65,504` under `res_scale = 8.0` or `64.0`. `cohere_ane_residual_scale` caps `48L` models at **`res_scale = 2.0`** paired with peak-guarded `mil_rmsnorm` (`guard = max(0.25 * peak, 1.0)`), keeping Stage 2 overflow-free (`ANE cos = 0.99965`).
5. **Exact `≤ 16×` Q/K Subnormal Lift (`qk_subnormal_lift_scale`):**
   Lifts small Q/K projection weights before `q_norm`/`k_norm` by a power-of-two factor strictly capped at `16×` (never `32×`, keeping worst-case `q^2` sums below `32,768`).
6. **Deterministic 6-Token Control Prefix & Untrained Token Ban (`PromptSpec`):**
   `["▁", "<|startofcontext|>", "<|startoftranscript|>", "<|pnc|>", "<|clean|>" | "<|verbatim|>", "<|lang|>" | "<|unklang|>"]`.
   `<|nopnc|>` and `<|nospeech|>` sit at the untrained init floor (`cos +0.86–0.88` to unused `<|spltoken*|>` rows), so `punctuate=False` fails loudly in both Python and C++. `<|unklang|>` routes via `dec.0.self_norm` RMSNorm and is preserved in `SpecialEmbedTable`.

---

## 3. Five Mechanical Promotion Gates & `ane-weights cohere-pipeline`

All Cohere re-exports run through [`ane-weights cohere-pipeline`](../python/ane_weights/cohere/pipeline.py) (`CoherePipelineFSM`), staging into a temp directory and atomically promoting `--out` only when all five gates pass:

1. **Immutable Stock Gate & Provenance (`inspect_cohere_checkpoint`):** Refuses unverified derived checkpoints; resolves immutable `model.stock.safetensors` and propagates weight-edit provenance end-to-end (`model.stock.safetensors` -> `weight_edit_manifest.json` -> `cpu_head.safetensors` metadata -> `cohere_pipeline_report.json` -> `bundle_manifest.json`).
2. **Control-Token Vitality Gate (`validate_control_token_vitality`):** Fails if any of the 20 trained control/language tokens falls below `0.5×` median vocab norm or aligns (`cos > 0.50`) with unused `<|spltoken*|>` rows.
3. **Outlier / Key-Match / Rank-1 Protection Gate (`build_encoder_q4_protection_plan`):** Fails if `fp8_scales.safetensors` has `0` matches or missing required / partial fused ops, tracks unprofiled `pw2` as `None`, and enforces the §2 `FP16`/`Q8` MAC law (`validate_encoder_op_precision_tiers`).
4. **Direct MIL / Allowlist / `100%` ANE & Jetsam Byte Budget Gates (`verify_cohere_bundle`, `expected_cpu_head_v2_keys`/`v3`, `inspect_compute_plan`, `validate_bundle_jetsam_budget`):** Audits exported single-function or MultiFunction (`encoder_s{0..2}.mlmodelc`) `.mlmodelc` stages directly from `model.mil` (`parse_mil_functions`) + `weights/weight.bin` (requiring `SWIGLU_DOWN_GAUGE = 16.0`, `PW2_DOWN_GAUGE = 4.0`, uniform gauge basis across every layer/stage/bucket, peak-guarded `RMSNorm`, zero quantized non-layer/RoPE constants, symmetric Q8 scales), supports `--gptq-w4`, `--multifunction`, and `--decoder-q4` (`cohere_cpu_head_v3` with automatic provenance-preserving reconciliation from repaired `v2` heads) through the same atomic promotion FSM, rejects extra/missing `cpu_head.safetensors` tensors, forbidden `Q4_b64` nibble `0` (`-8`), or CPU/GPU CoreML fallbacks, and enforces the `1,280 MiB` (`2.0B q4`) / `2,400 MiB` (`2.0B q8`) budgets.
5. **Memory, Zero-Alloc Scratch & Statistical Non-Inferiority Gates (`tests/unit/cohere_core_test.cpp`, `eval compare --gate`, `bench/latency.py --baseline`):** Asserts `CohereDecoder::total_weight_bytes() <= 1.15 × quantized_weight_bytes()`, zero scratch reallocation across `decode()`, and paired-bootstrap BCa TOST (`norm_wer_pct`, protected slices, `aligned_punct_f1_pct`, `ECE`, live `mean`/`p90` lag, `0` non-speech hallucinations) + latency gating when baselines are supplied.

```sh
# Download the pre-compiled SHA-256-verified unified bundle:
ane-dictate download --model cohere        # 2.0B Q4 (unified macOS & iOS bundle; alias: cohere-q4)

# Fast audit only (1–6 s, no CoreML compile):
uv run ane-weights cohere-pipeline --model <source-cohere-dir> --dry-run

# Direct MIL + MILBlob v2 + SHA-256 verification of an exported bundle (v2 or v3 MultiFunction):
uv run ane-weights cohere-pipeline verify --bundle <path/to/coreml_q4>

# Full streamlined gated rebuild (GPTQ-W4 + shared MultiFunction t32+t112 + v3 Q4_b64 decoder):
uv run --extra coreml ane-weights cohere-pipeline \
  --model <source-cohere-dir> \
  --buckets 32,112 --multifunction --decoder-q4 \
  --gptq-w4 --calib-dir <calib-wav-dir> --gptq-block-cols 128 --gptq-skip-rtn-diag \
  --eval-stream ./build/eval-stream \
  --bench-bin ./build/ane-dictate \
  --baseline-quality-json base_quality.json \
  --baseline-bench-json base_bench.json
```

---

## 4. Measured Hardware Results (`v2`, `SWIGLU_DOWN_GAUGE = 16.0` + `PW2_DOWN_GAUGE = 4.0`, 2026-12-15)

### 4.1 Bundle Footprint, ANE Placement & Latency

| Platform & Model | Single-Bucket Footprint | `cpu_head_v2` | ANE Ops (`MLComputePlan`) | Warm Load | Inference Latency & M4 ANE Stress Verification |
|---|---:|---:|---:|---:|---|
| **M4 Max — `cohere` `2.0B q4` `v2`** (`48L`, `3×16L`, `FP16=15`, `Q8=34`, `W4=335`, unified macOS & iOS) | `1,275.6 MiB` | `159.1 MiB` | **`5,583 / 5,583`** (`100%`) | `245 ms` | `short_en` **`46.40 ms`** (`fe 1.80`, `enc 37.15`, `dec 7.45`), `long_en` **`133.85 ms`** (`ANE \|\| CPU`), `Peak 71–73 MB`, **`0` Inf / `0` NaN** |
| M4 Max — `cohere` `2.0B q8` `v2` *(retired historical ref.)* | `2,150.2 MiB` | ↓ | `5,583 / 5,583` (`100%`) | `234 ms` | `short_en` `47.35 ms` (`fe 1.75`, `enc 37.50`, `dec 7.55`), `long_en` `131.55 ms` (`ANE \|\| CPU`), `Peak 62–73 MB`, `0` Inf / `0` NaN |
| **iPhone 14 Pro Max (`A16`) — `cohere` `2.0B q4` `v2`** *(pre-`pw2`-gauge capture; current `PW2_DOWN_GAUGE = 4.0` exports place `5,583 / 5,583` `100%` ANE ops)* | `1,275.6 MiB` | ↓ | **`5,535 / 5,535`** (`100%` ANE, pre-`pw2`) | **`412.7 ms`** | `5.855 s` clip in **`149.98 ms`** (**`39.0×`** RTFx: frontend `6.75 ms`, 3-stage ANE `56.13 ms`, NEON INT8 dec `87.11 ms`; `0.0%` WER at `N = 17`, `0` Jetsam crashes) |

### 4.2 Freshly Verified `v2` Quality & Paired-Bootstrap 95% BCa Comparisons (`batch`)

#### `eval_quality_v1 --snr-sweep` (`67` speech + `2` non-speech clips, `N = 1,301` ref words, `0` non-speech insertions)

| Configuration | Raw `wer_pct` | `norm_wer_pct` | `open_asr_wer_pct` | `clean_human` Norm (`N = 200`) | SNR `25 / 10 / 5 / 0 / -5 dB` Norm (`N = 131`/lvl) | `ECE` | `RTFx` |
|---|---:|---:|---:|---:|---|---:|---:|
| **`cohere-coreml` `2.0B q8_v2`** (`--lang auto`) | **`5.76%`** | **`4.30%`** | **`4.30%`** | **`1.50%`** | `0.00 / 0.76 / 0.76 / 3.82 / 34.35%` *(sev. `19.08%`)* | `0.020` | `84.4` |
| **`cohere-coreml` `2.0B q4_v2`** (`--lang auto`) | **`6.53%`** | **`5.07%`** | **`5.07%`** | **`3.00%`** | `0.00 / 1.53 / 0.76 / 5.34 / 35.88%` *(sev. `20.61%`)* | `0.022` | `112.4` |

#### `locked_human_mde050_v1_strat600` (`598` multilingual clips `de/en/es/fr/it/nl` + `de+en`, `5,658.6 s`, `N_raw = 11,763`, `N_norm = 11,785`, `N_open_asr = 11,949`)

| Configuration | Raw `wer_pct` (`N = 11,763`) | `norm_wer_pct` (`N = 11,785`) | `open_asr_wer_pct` (`N = 11,949`, `[Wilson 95%]`) | `Aligned Punct F1` | `Question F1` | `ECE` | `RTFx` (`jobs=2`) |
|---|---:|---:|---:|---:|---:|---:|---:|
| **`cohere-coreml` `2.0B q8_v2`** (`--lang-mode corpus`, `gemv8_b64`) | **`5.01%`** | **`4.90%`** | **`4.76%`** `[4.39, 5.16]` | `79.5%` | `85.5%` | `0.023` | `40.2` |
| **`cohere-coreml` `2.0B q4_v2`** (`--lang-mode corpus`, `gemv8_b64`) | **`5.11%`** | **`4.98%`** | **`4.83%`** `[4.46, 5.23]` | `79.5%` | `85.5%` | `0.023` | `39.2` |
| **`cohere-coreml` `2.0B q8_v2`** (`--lang-mode auto`, `gemv8_b64`) | **`5.05%`** | **`4.95%`** | **`4.81%`** `[4.44, 5.21]` | `79.8%` | `85.3%` | `0.024` | `41.3` |
| **`cohere-coreml` `2.0B q4_v2`** (`--lang-mode auto`, `gemv8_b64`) | **`5.13%`** | **`5.00%`** | **`4.85%`** `[4.48, 5.25]` | `79.6%` | `85.0%` | `0.023` | `37.1` |

#### Paired-Bootstrap 95% BCa Gate Summary (`ane-weights eval compare`, `10,000` resamples, `margin = 0.50 pp`)

| Comparison (Baseline -> Candidate) | Suite (`N_norm`) | $\Delta$ Raw WER (`95% BCa`) | $\Delta$ Norm WER (`95% BCa`) | $\Delta$ OpenASR WER (`95% BCa`) | Paired Sign-Flip $p$ | Overall Norm WER TOST |
|---|---|---:|---:|---:|---:|---|
| `2.0B q8 pre-pw2 -> q8_v2` | `eval_quality_v1 auto` (`1,301`) | `0.00 pp` `[0.00, 0.00]` | `0.00 pp` `[0.00, 0.00]` | `0.00 pp` `[0.00, 0.00]` | `1.000` | **PASS** (`69/69` exact ties) |
| `2.0B q4 pre-pw2 -> q4_v2` | `eval_quality_v1 auto` (`1,301`) | `0.00 pp` `[0.00, 0.00]` | `0.00 pp` `[0.00, 0.00]` | `0.00 pp` `[0.00, 0.00]` | `1.000` | **PASS** (`69/69` exact ties) |
| `2.0B q4_v2 -> q8_v2` | `eval_quality_v1 auto` (`1,301`) | `-0.77 pp` `[-1.39, -0.31]` | `-0.77 pp` `[-1.39, -0.31]` | `-0.77 pp` `[-1.38, -0.31]` | `0.018` | **PASS** (upper bound `-0.31 < +0.50`) |
| `2.0B q8 pre-pw2 -> q8_v2` | `locked_strat600 auto` (`11,785`) | `+0.03 pp` `[-0.01, +0.14]` | `+0.03 pp` `[-0.01, +0.14]` | `+0.03 pp` `[-0.01, +0.14]` | `0.500` | **PASS** (`595/598` ties) |
| `2.0B q4 pre-pw2 -> q4_v2` | `locked_strat600 auto` (`11,785`) | `+0.01 pp` `[-0.03, +0.05]` | `+0.01 pp` `[-0.03, +0.05]` | `+0.01 pp` `[-0.03, +0.05]` | `1.000` | **PASS** (`593/598` ties, full gate PASS) |
| `2.0B q4_v2 -> q8_v2` | `locked_strat600 corpus` (`11,785`) | `-0.06 pp` `[-0.23, +0.12]` | `-0.03 pp` `[-0.20, +0.14]` | `-0.02 pp` `[-0.18, +0.16]` | `0.916` | **PASS** (`p = 1.0e-4`) |

### 4.3 First-Principles Runtime, `v3 Q4_b64` Decoder & Shared MultiFunction Benchmarks (M4 Max AC, 2026-12-17)

Back-to-back AC-power runs (`runs=10`) evaluating page-cache prefault/advice + eager `LaneTeam` warmup + zero-spill `4×4` `gemm8_b64` + fused Horner NEON softmax + parallel cross-attention (**Runtime Opts**), `cohere_cpu_head_v3` zero-`vsub` `Q4_b64` decoder layers (**`v3 Q4_b64`**), and full 48-layer CoreML MultiFunction `t32 + t112` export (`5,583 / 5,583` `100%` ANE ops on both `t32` and `t112`, `410.8 + 315.5 + 392.1 = 1,118.4 MiB` shared + `96.8 MiB` `cpu_head` = **`1,215.2 MiB`** total dual-bucket bundle):

| Configuration | `cpu_head` | `short_2s` (1.91s, `T=32`) Cold1st / Warm | `short_en` (5.63s, `T=112`) Cold1st / Warm | `long_en` (17.93s, `ANE \|\| CPU`) Warm Dec / Total (`RTFx`) | Live (`63` ticks) Dec / Wall | RSS (`short` / `long`) |
|---|---:|---|---|---|---|---|
| **Baseline `main`** (`v2 I8`, GPTQ-W4 `coreml_q4`) | `159.1 MiB` | `28.5` (Dec `9.8`) / `21.55 ms` (Dec `3.25`) | `67.9` (Dec `26.3`) / `48.20 ms` (Dec `9.20`) | `63.85` / `135.60 ms` (`132.2×`) | `535.2` / `2523.7 ms` | `255` / `270 MB` |
| **Runtime Opts** (`v2 I8`) | `159.1 MiB` | `28.1` (Dec `7.1`) / `21.05 ms` (Dec `2.90`) | `63.2` (Dec `22.1`) / **`46.10 ms`** (Dec **`7.30`**) | `61.90` / `134.40 ms` (`133.4×`) | `478.1` / `2466.6 ms` | `254` / `274 MB` |
| **Runtime Opts + `v3 Q4_b64`** | **`96.8 MiB`** | **`25.5`** (Dec **`5.9`**) / **`21.00 ms`** (Dec **`2.90`**) | **`59.7`** (Dec **`18.4`**) / `46.60 ms` (Dec `7.70`) | **`54.50`** / **`133.45 ms`** (**`134.4×`**) | **`447.6`** / **`2435.6 ms`** | **`198` / `209 MB`** |

- **Quality gate (`v2 I8 -> v3 Q4_b64` on identical GPTQ-W4 encoders, `eval_quality_v1 --snr-sweep`, `N = 1,301`):** **`PASS`** (`4.38% -> 4.46%` norm & OpenASR WER, `+0.08 pp`, 95% BCa CI `[+0.00%, +0.42%]`, `66/67` exact ties, Sign `p = 1.000`, `0` non-speech words, `ECE 0.0193 -> 0.0177`, `Aligned PunctF1 55.06 -> 55.37`).
- **Full 48L streamlined re-export (`--buckets 32,112 --multifunction --decoder-q4 --gptq-w4`, 28 disjoint 14-language FLEURS calib clips, `1,215.2 MiB` dual-bucket):** **`4.30%` norm & OpenASR WER (`5.76%` raw, `N = 1,301`, `0` non-speech words, `ECE 0.0164`, `120.8×` RTFx)**; daemon `bench/latency.py`: `short_en 46.60 ms` (`120.8×`), `long_en 133.75 ms` (`134.1×`, Dec `54.85 ms`). *(Physical iPhone A16 timing for `v3 Q4_b64` + MultiFunction is unverified; cutting per-token weight traffic `128 -> 75.5 MiB` projects ~1.6–1.7× faster decode at `51 GB/s` LPDDR5.)*
- **`a1266eb` lockstep A/B (`128 B` alignment, `LaneTeam` single `n_lanes_` + `static_gemv_` static-vs-steal dispatch, `gemm4_batch_blk` L1D tiling, `quantize_block64_regs`, `rmsnorm_and_rope_vec`, paired GQA-2 self-attention, `summarize_logits_neon` on M4 Max):** `sample_en` decoder `7.50 -> 6.60 ms` (**`1.14×`**), live stream decoder **`-27.8%`**.

---

## 5. Model-Agnostic Interpretability & Weight-Space Repair (`python/ane_weights/interp/`)

### 5.1 Leaf-Only Architecture & `AsrDecoderAdapter` Contract

[`python/ane_weights/interp/`](../python/ane_weights/interp/) is a strictly leaf-only interpretability and weight-space repair package ([`protocol.py`](../python/ane_weights/interp/protocol.py), [`jacobian.py`](../python/ane_weights/interp/jacobian.py), [`attribution.py`](../python/ane_weights/interp/attribution.py), [`solver.py`](../python/ane_weights/interp/solver.py), [`checkpoint.py`](../python/ane_weights/interp/checkpoint.py), [`report.py`](../python/ane_weights/interp/report.py), pure re-export [`__init__.py`](../python/ane_weights/interp/__init__.py)) mechanically enforced to have **zero imports from `ane_weights.cohere`** ([`test_coding_rules.py`](../tests/python/test_coding_rules.py)).

Any encoder-decoder or autoregressive ASR model integrates via `AsrDecoderAdapter` (`DecoderSpec`, `ActivationPatch`, `SubblockCotangents`, logit readout + exact `logit_diff_vjp`, linear-input extraction, tensor key resolution, and silence-basin predicates). `CohereAsrAdapter` ([`cohere/adapter.py`](../python/ane_weights/cohere/adapter.py)) is the Tier-1 implementation for Cohere Transcribe 2.0.

### 5.2 Jacobian Lens, Causal Attribution & Exact-VJP Solver

- **Jacobian Lens, step Jacobians & Hutchinson sketch ([`jacobian.py`](../python/ane_weights/interp/jacobian.py)):** Computes cumulative, same-position diagonal, and per-layer step Jacobians $J_{\ell \to \ell+1}$ with full spectral/conditioning diagnostics ($\sigma_1, \sigma_{\min}, \kappa$, effective rank, $r_{90}, r_{99}$, non-normality, cross-position coupling) and linear CKA comparison (`linear_cka`, `compare_jacobian_lenses`). Fast randomized Rademacher/Hutchinson sketching (`fit-lens --sketch-probes 16`) runs in **`13.9 s`** on `2.0B` (vs `~85 s` for the exact lens), with `+0.9%..+5.3%` Frobenius error on `L1–L7` and exact output on `L8`.
- **Exact sub-block J-DLA, mel occlusion & counterfactual patching ([`attribution.py`](../python/ane_weights/interp/attribution.py), [`report.py`](../python/ane_weights/interp/report.py)):**
  - Exact intra-layer sub-block J-DLA (`after_self`, `after_cross`, `after_ffn`) + `h_0` embedding attribution achieves step-0 projected telescoping error **`4.1e-7`** on `2.0B`, paired with signed & norm encoder-frame VJP.
  - Pure-NumPy FFT mel-band and time-bin causal occlusion (`compute_mel_band_occlusion`) pinpoints the `120–900 Hz` breath hallucination trigger on `2.0B` at `[259–614 Hz]` (`+0.645`) and `[0–259 Hz]` (`+0.495`), with all bands `> 1.1 kHz` negative.
  - Counterfactual `ActivationPatch` sweeps (`patch` subcommand) verify exact J-DLA against real causal restoration: **Pearson `r = 0.945`**, **Spearman `r = 0.939`** (top-10 components), and **`r = 0.974`** across cross-attention heads on `2.0B`.
  - Standalone zero-dependency Markdown and HTML SVG diagnostic reports are generated via `--report-md` and `--report-html`.
- **Sequential exact-VJP nullspace/ridge weight-space solver ([`solver.py`](../python/ane_weights/interp/solver.py), [`checkpoint.py`](../python/ane_weights/interp/checkpoint.py)):** `solve_sequential_exact_vjp` solves layer-wise nullspace/ridge updates with first-class `sample_weights`, a Woodbury/dual fast exact-nullspace path, cached PSD `CovarianceSpec`, symmetric deployed quantization simulation (`--sim-quant none|bf16|bf16_matrix8`), and full-transcript teacher-forced `mean_kl`/`max_kl` gating. Approved edits propagate provenance end-to-end: `model.stock.safetensors` (immutable) -> `weight_edit_manifest.json` -> `cpu_head.safetensors` metadata -> `cohere_pipeline_report.json` -> `bundle_manifest.json`.

### 5.3 `ane-weights cohere-trace` CLI Reference ([`trace_cli.py`](../python/ane_weights/cohere/trace_cli.py))

| Subcommand | Purpose | Key Flags |
|---|---|---|
| `fit-lens` | Fit decoder `JacobianLens` `.npz` or fast Hutchinson sketch JSON | `--sketch-probes`, `--compute-step-jacobians`, `--fp64-vjp`, `--compute-diag`, `--out` |
| `trace` | Trace one WAV with Aux-CTC, Logit/J-Lens, exact sub-block J-DLA, VJP & mel occlusion | `--exact-subblock-jdla`, `--mel-occlusion-bands`, `--lens`, `--report-md`, `--report-html` |
| `patch` | Counterfactual clean-to-corrupt `ActivationPatch` vs exact J-DLA correlation | `--clean-audio`, `--corrupt-audio`, `--components`, `--top-k`, `--report-md`, `--report-html` |
| `compare` | Diff two checkpoints on text, step-0 margins, full-transcript KL & Jacobian CKA | `--model-a`, `--model-b`, `--lens-a`, `--lens-b`, `--report-md`, `--report-html` |
| `audit` | Audit non-speech hallucinations and rank causal heads | `--speech-dir`, `--nonspeech-dir`, `--use-trigger-bank`, `--ablate-top-k`, `--fp64-vjp` |
| `edit-weights` *(alias `edit`)* | Solve & gate weight-space repair and export derived checkpoint | `--solver sequential-vjp\|averaged-lens`, `--multi-prompt`, `--sim-quant bf16_matrix8`, `--verbatim-boost`, `--max-speech-max-kl`, `--trailing-silence`, `--augment-speech-cov`, `--report-md`, `--report-html` |

```sh
# Fast 16-probe Hutchinson spectral sketch (13.9 s on 2.0B):
uv run ane-weights cohere-trace fit-lens --model-dir <cohere-dir> --audio-dir <wav-dir> --sketch-probes 16 --out sketch.json

# Exact sub-block J-DLA + FFT mel-band occlusion + HTML/Markdown report:
uv run ane-weights cohere-trace trace --model-dir <cohere-dir> --wav <clip.wav> --exact-subblock-jdla --mel-occlusion-bands 8 --report-md trace.md --report-html trace.html

# v2 sequential exact-VJP weight-space repair on L5–L7 ffn.down_proj:
uv run ane-weights cohere-trace edit-weights --model-dir <cohere-dir> --speech-dir <speech-dir> --nonspeech-dir <nonspeech-dir> \
  --solver sequential-vjp --layers 5,6,7 --lambda-preserve 500 --max-rel-frob 0.08 \
  --multi-prompt --sim-quant bf16_matrix8 --trailing-silence --augment-speech-cov --out-dir <repaired-dir>
```

### 5.4 Freshly Measured Real-ANE `2.0B` Weight-Space Repair Results

Evaluated on real Apple Silicon ANE (`v2` sequential exact-VJP on `L5, L6, L7 ffn.down_proj`, `lambda_preserve = 500`, `max_rel_frob = 0.08`):

| Evaluation Suite | Bundle | Before -> After | Notes & Statistical Gate |
|---|---|---|---|
| **`eval_quality_v1 --snr-sweep`** (`N = 1,301`) | `coreml_q8` | **`4.304% -> 4.304%`** norm & OpenASR WER (`5.76%` raw) | `Δ = 0.0%`, paired bootstrap 95% CI **`[0.0, 0.0]`**, `118.2` RTFx, `2,150.2 / 2,400 MiB` |
| **`eval_quality_v1 --snr-sweep`** (`N = 1,301`) | `coreml_q4` | **`4.996% -> 4.996%`** norm & OpenASR WER (`6.46%` raw) | `Δ = 0.0%`, paired bootstrap 95% CI **`[0.0, 0.0]`**, `115.2` RTFx, `1,275.6 / 1,280 MiB` |
| **`eval health-gates`** | `coreml_q8` | **`6/6 PASS`** | `RTF = 0.0132`, `100%` Q-recall, `2.70%` `+5 dB` cafe |
| **14-language FLEURS** (`28` clips, `N = 848`) | `coreml_q8` | `19.69% -> 19.81%` norm WER | `0` dropped/substituted words |
| **126-clip × 8-mode non-speech stress** (`1,008` evals) | `coreml_q8` | **`72/1,008 -> 6/1,008` (`-91.7%`)** | All 8 prompt modes on real ANE `q8` |
| **Held-out non-speech (all 8 modes, `504` evals)** | `coreml_q8` | **`30/504 -> 3/504` (`-90.0%`)** | Disjoint held-out clips across all 8 modes |
| **Held-out non-speech (clean modes, `315` evals)** | `coreml_q8` | **`12/315 -> 0/315` (`-100%`)** | Zero hallucinations across held-out clean modes |
