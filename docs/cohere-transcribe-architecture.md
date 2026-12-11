# Cohere Transcribe 2.0 (`cohere_asr_v2`) ANE Mixed-Precision & Gated Pipeline Architecture

This document specifies the first-principles integration of **`CohereLabs/cohere-transcribe-2.0`** (`2.0B`, Apache-2.0) and **`cohere-transcribe-2.0-nano`** (`0.45B`, Apache-2.0) across [`src/asr/cohere/`](../src/asr/cohere/), [`python/ane_weights/cohere/`](../python/ane_weights/cohere/), and [`export/cohere_coreml.py`](../export/cohere_coreml.py).

---

## 1. Deployed Mixed-Precision Layout (`3-Tier ANE` + `cohere_cpu_head_v2` Matrix8)

`CohereAsrV2ForConditionalGeneration` separates `~92%` of its parameters into a parallel `80 ms`-frame FastConformer encoder (`48L`, `d=1280` for `2.0B`; `24L`, `d=768` for `Nano`; `SwiGLU`, `RMSNorm`, per-head `q_norm`/`k_norm`, 1D `RoPE`) and `~8%` into an `8L`/`4L` `d=1024` GQA (`8Q/4KV`) decoder.

The deployed `coreml_q4` bundles ship **zero dead `aux_ctc` weights** and **zero duplicate FP16 embeddings**:

| Subsystem (`python/ane_weights/cohere/spec.py`) | Precision Tier | Deployed `2.0B` / `Nano` (`q4`) |
|---|---|---|
| `encoder` general body (`L1..L_{N-3}`) | **`W4_LUT`** (`group_size=32`, `enable_per_channel_scale=False`, `3 × 16L` / `1 × 24L` ANE) | `1,116.5 MiB` / `207.7 MiB` |
| `encoder` boundary (`L0, L_{N-2}, L_{N-1}`), `kurt >= 20`, rank-1 spikes (`fp8 < 150`) | **`Q8_CHANNEL`** | `34` ops / `23` ops |
| `encoder` massive-activation ops (`fp8 >= 1000`, or protected with `fp8 >= 150`) | **`FP16`** | `15` ops / `7` ops |
| `RMSNorm`, `q_norm`/`k_norm`, BN-folded `depthwise_conv` | **`FP16`** | Included above |
| `cpu_head.safetensors` (`cohere_cpu_head_v2`, `22`-token `SpecialEmbedTable`) | **Matrix8 (`I8`+`F32`)** + `F32` overrides (CPU Accelerate + NEON) | **`159.1 MiB`** / **`84.8 MiB`** *(-48% vs v1 F16)* |
| **Total Single-Bucket Bundle (`T=112`, `0` CPU/GPU encoder ops)** | **ANE + NEON CPU head** | **`1,275.6 MiB`** *(≤ 1,280 MiB)* / **`292.6 MiB`** *(≤ 330 MiB)* |

* **Mandatory `enable_per_channel_scale=False` ([`cohere_coreml.py`](../export/cohere_coreml.py)):** Setting it to `True` emits `constexpr_blockwise_shift_scale` ops that fall back `100%` to CPU (`0/24` ANE ops, `3×` larger, `7.9×` slower).

---

## 2. Apple Silicon ANE Hardware Laws & Numerical Invariants

1. **ANE `Q8` `×127` Fixed-Point MAC Saturation Law (`build_encoder_q4_protection_plan`):**
   CoreML `OpLinearQuantizerConfig(dtype="int8")` scales inputs by `127` inside the ANE's `±32,768` signed fixed-point MAC accumulator (`22,644` peak `fp8_scale` on `2.0B L45.ff1.down` overflows to `cos = 0.8999`, `27.1%` WER). `build_encoder_q4_protection_plan` promotes ops with `fp8_scale >= 1000.0` (`COHERE_FP16_ANE_MAC_THRESHOLD`) or protected ops with `fp8_scale >= 150.0` (`COHERE_Q8_MAX_SAFE_FP8_SCALE`) to `FP16`, while `excess_kurtosis >= 20.0`, isolated rank-1 spikes (`s_0^2 / ||W||_F^2 >= max(0.12, 3 · MP_edge)`), and boundary layers use `Q8` below `fp8_scale = 150`.
2. **Residual-Stream Exponent Gauge (`cohere_ane_residual_scale` & `ane_rmsnorm_exponent_gauge`):**
   - **`Nano` (`24L`):** Keeps `res_scale = 64.0`, lifting `rms_norm_eps = 2^-32` to `2^-20` inside FP16 normal range with zero mantissa rounding.
   - **`2.0B` (`48L`):** Unscaled sink frames reach `|h| ≈ 6,740`, overflowing `FP16_MAX = 65,504` under `res_scale = 8.0` or `64.0`. `cohere_ane_residual_scale` caps `48L` models at **`res_scale = 2.0`** paired with peak-guarded `mil_rmsnorm` (`guard = max(0.25 * peak, 1.0)`), keeping Stage 2 overflow-free (`ANE cos = 0.99965`).
3. **Exact `≤ 16×` Q/K Subnormal Lift (`qk_subnormal_lift_scale`):**
   Lifts small Q/K projection weights before `q_norm`/`k_norm` by a power-of-two factor strictly capped at `16×` (never `32×`, keeping worst-case `q^2` sums below `32,768`).
4. **Deterministic 6-Token Control Prefix & Untrained Token Ban (`PromptSpec`):**
   `["▁", "<|startofcontext|>", "<|startoftranscript|>", "<|pnc|>", "<|clean|>" | "<|verbatim|>", "<|lang|>" | "<|unklang|>"]`.
   `<|nopnc|>` and `<|nospeech|>` sit at the untrained init floor (`cos +0.86–0.88` to unused `<|spltoken*|>` rows), so `punctuate=False` fails loudly in both Python and C++. `<|unklang|>` routes via `dec.0.self_norm` RMSNorm and is preserved in `SpecialEmbedTable`.

---

## 3. Five Mechanical Promotion Gates & `ane-weights cohere-pipeline`

All Cohere re-exports run through [`ane-weights cohere-pipeline`](../python/ane_weights/cohere/pipeline.py) (`CoherePipelineFSM`), staging into a temp directory and atomically promoting `--out` only when all five gates pass:

1. **Immutable Stock Gate (`inspect_cohere_checkpoint`):** Refuses derived checkpoints; resolves `model.stock.safetensors`.
2. **Control-Token Vitality Gate (`validate_control_token_vitality`):** Fails if any of the 20 trained control/language tokens falls below `0.5×` median vocab norm or aligns (`cos > 0.50`) with unused `<|spltoken*|>` rows.
3. **Outlier / Key-Match / Rank-1 Protection Gate (`build_encoder_q4_protection_plan`):** Fails if `fp8_scales.safetensors` has `0` matches and enforces the §2 `FP16`/`Q8` tier rules.
4. **Allowlist, `100%` ANE & Jetsam Byte Budget Gates (`expected_cpu_head_v2_keys`, `inspect_compute_plan`, `validate_bundle_jetsam_budget`):** Rejects extra/missing `cpu_head.safetensors` tensors, CPU/GPU CoreML fallbacks, or bundles exceeding the `1,280 MiB` (`2.0B q4`) / `330 MiB` (`Nano q4`) budgets.
5. **Memory, Zero-Alloc Scratch & Statistical Non-Inferiority Gates (`tests/unit/cohere_core_test.cpp`, `eval compare --gate`, `bench/latency.py --baseline`):** Asserts `CohereDecoder::total_weight_bytes() <= 1.15 × quantized_weight_bytes()`, zero scratch reallocation across `decode()`, and paired bootstrap/TOST + latency gating when baselines are supplied.

```sh
# Download pre-compiled SHA-256-verified bundles:
ane-dictate download --model cohere        # 2.0B Q8 (Mac optimal)
ane-dictate download --model cohere-q4     # 2.0B Q4 (compact / iOS-parity)
ane-dictate download --model cohere-nano   # 0.45B Nano Q4 (fast / low-RAM)

# Fast audit only (1–6 s, no CoreML compile):
uv run ane-weights cohere-pipeline --model <source-cohere-dir> --dry-run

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

## 4. Measured Hardware Results (2026-12-11)

| Platform & Model | Bundle Size | `cpu_head_v2` | ANE Ops | Warm Load | Inference Latency & WER |
|---|---:|---:|---:|---:|---|
| **M4 Max — `cohere-nano` `q4`** (`24L`) | `292.6 MiB` | `84.8 MiB` | `2,240 / 2,240` (`100%`) | `89 ms` | `short_en` `43.0 ms`, `long_en` `132.4 ms`, `Peak 178 MB`; 67-clip **`6.38%`** |
| **M4 Max — `cohere` `2.0B q4`** (`48L`, `3×16L`, `FP16=15`) | `1,275.6 MiB` | `159.1 MiB` | `5,439 / 5,439` (`100%`) | `194 ms` | `short_en` `99.3 ms`, `long_en` `295.2 ms`, `Peak 287 MB`; 67-clip **`5.07%`** |
| **M4 Max — `cohere` `2.0B q8`** (`48L`, `3×16L`, `FP16=23`, Mac optimal) | `2,150.1 MiB` | ↓ | ↓ | `192 ms` | `short_en` **`64.85 ms`** (`2.4×` NEON dec), `long_en` `290.5 ms`, `Peak 282 MB`; 67-clip **`4.46%`** batch (`-12.1%` rel vs `q4`, 95% BCa `[-1.21, -0.18]`) / **`6.07%`** live (`-7.23 pp`) |
| **iPhone 14 Pro Max (`A16`) — `cohere` `2.0B q4`** | `1,275.6 MiB` | ↓ | ↓ | `1.86 s` | `5.855 s` clip in **`221.2 ms`** (`26.5×` RTFx, `0.0%` WER, `0` Jetsam crashes) |
