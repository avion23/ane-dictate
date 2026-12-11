# Cohere Transcribe 2.0 (`cohere_asr_v2`) ANE Mixed-Precision & Gated Pipeline Architecture

This document specifies the first-principles integration of **`CohereLabs/cohere-transcribe-2.0`** (`2.0B`, Apache-2.0) and **`cohere-transcribe-2.0-nano`** (`0.45B`, Apache-2.0) across [`src/asr/cohere/`](../src/asr/cohere/), [`python/ane_weights/cohere/`](../python/ane_weights/cohere/), and [`export/cohere_coreml.py`](../export/cohere_coreml.py).

---

## 1. Deployed Mixed-Precision Layout (`3-Tier ANE` + `cohere_cpu_head_v2` Matrix8)

`CohereAsrV2ForConditionalGeneration` separates `~92%` of its parameters into a parallel `80 ms`-frame FastConformer encoder (`48L`, `d=1280` for `2.0B`; `24L`, `d=768` for `Nano`; `SwiGLU`, `RMSNorm`, per-head `q_norm`/`k_norm`, 1D `RoPE`) and `~8%` into an `8L`/`4L` `d=1024` GQA (`8Q/4KV`) decoder.

The deployed `coreml_q4` bundles ship **zero dead `aux_ctc` weights** and **zero duplicate FP16 embeddings**:

| Subsystem (`python/ane_weights/cohere/spec.py`) | Precision Tier | Runtime Placement | Deployed `2.0B` / `Nano` (`q4`) |
|---|---|---|---|
| `encoder` general body (`L1..L_{N-3}`) | **`W4_LUT`** (group-32 FP16 centroids, `enable_per_channel_scale=False`) | CoreML ANE (`3 × 16L` stages for `2.0B`; `1 × 24L` for `Nano`) | `1,116.5 MiB` / `207.7 MiB` *(all 3 stages / 1 stage)* |
| `encoder` low-act boundary (`L0, L_{N-2}, L_{N-1}`), `kurt >= 20`, rank-1 spikes | **`Q8_CHANNEL`** (only when `fp8_scale < 150`) | CoreML ANE (in-graph) | `34` ops (`2.0B`) / `23` ops (`Nano`) |
| `encoder` massive-activation ops (`fp8_scale >= 1000`, or protected op with `fp8_scale >= 150`) | **`FP16`** (zero `×127` ANE MAC scaling) | CoreML ANE (in-graph) | `15` ops (`2.0B`) / `7` ops (`Nano`) |
| `RMSNorm`, `q_norm`/`k_norm`, BN-folded `depthwise_conv` | **`FP16`** | CoreML ANE (in-graph) | Included above |
| `cpu_head.safetensors` (`cohere_cpu_head_v2`): Mel + `8×` subsampler + GQA/SwiGLU decoder + tied `lm_head` + `22`-token FP32 `SpecialEmbedTable` (`~88 KiB`) | **Pre-quantized `Matrix8` (`I8` + `F32` scales)** + `F32` special overrides | CPU Accelerate + NEON `vdotq_s32` / `dequantize_row` (`cohere_cpu.cpp`) | **`159.1 MiB`** / **`84.8 MiB`** *(-48% vs v1 F16)* |
| **Total Deployed Single-Bucket Bundle (`T=112`)** | **`100%` ANE (`0` CPU / `0` GPU ops)** | `iOS` & `macOS` | **`1,275.6 MiB`** *(≤ 1,280 MiB)* / **`292.6 MiB`** *(≤ 330 MiB)* |

* **Why `enable_per_channel_scale=False` is mandatory:** Enabling `enable_per_channel_scale=True` in `OpPalettizerConfig` on CoreML iOS 18 / macOS 15 emits chained `constexpr_blockwise_shift_scale` ops that fall back `100%` to CPU (`0/24` ANE ops, `3×` larger, `7.9×` slower).

---

## 2. Apple Silicon ANE Hardware Laws & Numerical Invariants

1. **ANE `Q8` `×127` Fixed-Point MAC Saturation Law (`build_encoder_q4_protection_plan`):**
   CoreML `OpLinearQuantizerConfig(dtype="int8")` multiplies input activations by `127` inside the ANE's `±32,768` signed fixed-point MAC accumulator before post-MAC scaling. On `2.0B` massive-activation ops (up to `fp8_scale = 22,644` on `L45.ff1.down`), `Q8` causes ANE MAC overflow (`cos = 0.8999`, `27.1%` WER, broken timestamps) while CPU `Q8` remains `0.9997`. By contrast, **`W4_LUT`** (FP16 centroids) and **`FP16`** do not amplify by `127`. Therefore:
   - Any protected op with `fp8_scale >= 150.0` (`COHERE_Q8_MAX_SAFE_FP8_SCALE`) **must** use **`FP16`**, never `Q8`.
   - Massive-activation ops (`fp8_scale >= 1000.0`, `COHERE_FP16_ANE_MAC_THRESHOLD`) promote directly to `FP16`.
   - Heavy-tail (`excess_kurtosis >= 20.0`, catching `pw2` absent from `fp8_scales.safetensors`), isolated rank-1 spectral spikes (`s_0^2 / ||W||_F^2 >= max(0.12, 3 · MP_edge)`, catching `2B L36.att_out`), and boundary layers (`L0, L_{N-2}, L_{N-1}`) use `Q8` if `fp8_scale < 150`, else `FP16`.
2. **Residual-Stream Exponent Gauge (`cohere_ane_residual_scale` & `ane_rmsnorm_exponent_gauge`):**
   - **`Nano` (`24L`):** Keeps `res_scale = 64.0`, lifting `rms_norm_eps = 2^-32` to `2^-20` inside FP16 normal range with zero mantissa rounding and zero peak-guard overhead.
   - **`2.0B` (`48L`):** Unscaled sink frames reach `|h| ≈ 6,740`, overflowing `FP16_MAX = 65,504` under `res_scale = 8.0` or `64.0`. `cohere_ane_residual_scale` caps `48L` models at **`res_scale = 2.0`** paired with peak-guarded `mil_rmsnorm` (`guard = max(0.25 * peak, 1.0)`), keeping Stage 2 overflow-free (`ANE cos = 0.99965`).
3. **Exact `≤ 16×` Q/K Subnormal Lift (`qk_subnormal_lift_scale`):**
   Lifts small Q/K projection weights before `q_norm`/`k_norm` by a power-of-two factor strictly capped at `16×` (never `32×`, keeping worst-case `q^2` sums below `32,768`).
4. **Deterministic 6-Token Control Prefix & Untrained Token Ban (`PromptSpec`):**
   `["▁", "<|startofcontext|>", "<|startoftranscript|>", "<|pnc|>", "<|clean|>" | "<|verbatim|>", "<|lang|>" | "<|unklang|>"]`.
   `<|nopnc|>` and `<|nospeech|>` sit at the untrained init floor (`cos +0.86–0.88` to unused `<|spltoken*|>` rows), so `punctuate=False` fails loudly in both Python and C++. `<|unklang|>` works empirically across all 7 European languages via `dec.0.self_norm` RMSNorm direction and is preserved in `SpecialEmbedTable`.

---

## 3. Five Mechanical "Eternal Law" Gates & `ane-weights cohere-pipeline`

All Cohere re-exports run through [`ane-weights cohere-pipeline`](../python/ane_weights/cohere/pipeline.py), an explicit introspectable FSM (`CoherePipelineFSM`) that stages into a temporary directory and atomically promotes `--out` **only** when every gate passes (leaving existing bundles untouched on failure):

1. **Immutable Stock Gate (`inspect_cohere_checkpoint`):** Refuses derived checkpoints by default; resolves `model.stock.safetensors`.
2. **Control-Token Vitality Gate (`validate_control_token_vitality`):** Fails if any of the 20 trained control/language tokens drops below `0.5×` median vocab norm **or** aligns (`cos > 0.50`) with the unused `<|spltoken*|>` centroid.
3. **Outlier / Key-Match / Rank-1 Protection Gate (`build_encoder_q4_protection_plan`):** Fails loudly if `fp8_scales.safetensors` has `0` key matches; enforces the ANE `Q8` `fp8 < 150` law plus kurtosis and Marchenko–Pastur rank-1 spike detection.
4. **Dead-Tensor Allowlist, `100%` ANE & Jetsam Byte Budget Gates (`expected_cpu_head_v2_keys`, `inspect_compute_plan`, `validate_bundle_jetsam_budget`):** Rejects any extra/missing `cpu_head.safetensors` tensor, any CPU/GPU CoreML fallback op, or any single-bucket bundle exceeding **`1,280 MiB` (`2.0B q4`)** / **`330 MiB` (`Nano q4`)**.
5. **C++ Memory-Amplification, Zero-Alloc Scratch & Statistical Non-Inferiority Gates (`tests/unit/cohere_core_test.cpp`, `eval compare --gate`, `bench/latency.py --baseline`):** Asserts `CohereDecoder::total_weight_bytes() <= 1.15 × quantized_weight_bytes()`, zero scratch reallocation across consecutive `decode()` calls, and optional paired utterance-clustered bootstrap + TOST non-inferiority & latency gating before promotion.

```sh
# Download pre-compiled SHA-256-verified bundles:
ane-dictate download --model cohere        # 2.0B Q8 (Mac optimal)
ane-dictate download --model cohere-q4     # 2.0B Q4 (compact / iOS-parity)
ane-dictate download --model cohere-nano   # 0.45B Nano Q4 (fast / low-RAM)

# Fast audit only (1–6 s, no CoreML compile):
uv run ane-weights cohere-pipeline --model "$HOME/Library/Application Support/ane-dictate/cohere" --dry-run

# Full gated rebuild + atomic promotion:
uv run ane-weights cohere-pipeline \
  --model "$HOME/Library/Application Support/ane-dictate/cohere" \
  --buckets 112 \
  --eval-stream ./build/eval-stream \
  --bench-bin ./build/ane-dictate
```

---

## 4. Measured Hardware Results (2026-12-11)

| Platform & Model | Bundle (`q4`) | `cpu_head_v2` | ANE Ops | Warm Load | Inference Latency (`WER`) |
|---|---:|---:|---:|---:|---|
| **M4 Max — `cohere-nano` `q4`** (`24L`) | `292.6 MiB` | `84.8 MiB` | `2,240 / 2,240` (`100%`) | `89 ms` | `short_en` `43.0 ms`, `long_en` `132.4 ms`, `Peak 178 MB`; 67-clip SNR-sweep **`6.38%`** (`0` nonspeech) |
| **M4 Max — `cohere` `2.0B q4`** (`48L`, `3×16L`, `FP16=15`) | `1,275.6 MiB` | `159.1 MiB` | `5,439 / 5,439` (`100%`) | `194 ms` | `short_en` `99.3 ms`, `long_en` `295.2 ms`, `Peak 287 MB`; 67-clip SNR-sweep **`5.07%`** (`0` nonspeech) |
| **M4 Max — `cohere` `2.0B q8`** (`48L`, `3×16L`, `FP16=23`, `2.4×` NEON decoder, Mac optimal) | `2,150.1 MiB` | `159.1 MiB` | `5,439 / 5,439` (`100%`) | `192 ms` | `short_en` **`64.85 ms`** (`2.4×` NEON dec), `long_en` `290.5 ms`, `Peak 282 MB`; 67-clip SNR-sweep **`4.46%`** batch (`-12.1%` rel vs `q4`, 95% BCa `[-1.21, -0.18]`, `0` nonspeech) / **`6.07%`** live (`-7.23 pp`) |
| **iPhone 14 Pro Max (`A16`) — `cohere` `2.0B q4`** (iOS optimal) | `1,275.6 MiB` | `159.1 MiB` | `5,439 / 5,439` (`100%`) | `1.86 s` | `5.855 s` clip in **`221.2 ms`** (`26.5×` RTFx, `0.0%` WER, `0` Jetsam crashes) |
