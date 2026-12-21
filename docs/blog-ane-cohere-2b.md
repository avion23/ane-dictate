# Running a 2.0-Billion-Parameter Speech Model Locally on the Apple Neural Engine in 59.9 MiB of Dirty RAM

Putting a 48-layer, 2.0-billion-parameter Conformer onto Apple's Neural Engine (ANE) for live macOS and iOS dictation looks straightforward on paper—until the hardware's undocumented fixed-point MAC accumulator silently latches to `±Inf`, CoreML's per-channel scale op drops 100% of your encoder onto the CPU, your dirty memory footprint blows past mobile Jetsam limits, and `±2 LSB` of CoreAudio startup dither traps the final word of every sentence in the streaming buffer.

> **Historical snapshot note:** `cohere-nano` (`0.45B`, 24L) and separate `q8` bundle shipping documented below are retired historical research configurations. Current `ane-dictate` releases ship unified **Cohere Transcribe 2.0 (`2.0B q4`, `coreml_q4`)** exclusively across macOS and iOS (`src/cli/main.cpp` rejects `--precision q8`), and the headline M4 Max `v2` table below reflects that original benchmark run (see [`README.md`](../README.md) and [`docs/cohere-transcribe-architecture.md`](cohere-transcribe-architecture.md) for current `v3 Q4_b64` + MultiFunction measurements).

This post documents the first-principles hardware characterization, quantization numerics, memory/SIMD systems engineering, and real-time audio debugging behind running **[Cohere Transcribe 2.0](https://huggingface.co/CohereLabs/cohere-transcribe-2.0)** (`2.0B` 48-layer, plus historical `Nano` `0.45B` 24-layer) locally in [`ane-dictate`](../README.md) with **0% GPU usage**, **100% ANE encoder placement**, and **zero locks** across the C++17 runtime.

Every number below is measured directly on Apple M4 Max (`h16g`) and physical iPhone 14 Pro Max (`A16`) hardware, cross-checked against [`docs/ane-hardware.md`](ane-hardware.md), [`docs/cohere-transcribe-architecture.md`](cohere-transcribe-architecture.md), and [`docs/weight-optimization.md`](weight-optimization.md).

---

## Headline Verified Results

| Platform & Configuration | Bundle Size | ANE Encoder Ops | Dirty / Peak Footprint | Latency & Throughput | Verified OpenASR WER (`batch`, `v2`) |
| :--- | ---: | ---: | :--- | :--- | :--- |
| **M4 Max — `cohere` `2.0B q8` `v2`** (`48L`, `3×16L`) | `2,150.2 MiB` | **`5,583 / 5,583`** (`100%`) | **`60–76 MB`** peak (`159.1 MiB` `mmap` head, `229–245 MB` RSS) | **`46.75 ms`** `short_en` (`5.6 s`), **`131.95 ms`** `long_en` (`17.9 s`, `ANE || CPU`), `261 ms` warm boot (`37.45 ms` 3-stage ANE) | `eval_quality_v1` (`N = 1,301`): **`4.30%`** *(raw `5.76%`, norm `4.30%`, `0` non-speech)*; `locked_strat600` (`N = 11,949`): **`4.81%`** *(raw `5.05%`, norm `4.95%`)* |
| **M4 Max — `cohere` `2.0B q4` `v2`** (`48L`, `3×16L`) | `1,275.6 MiB` | **`5,583 / 5,583`** (`100%`) | **`60–74 MB`** peak (`159.1 MiB` `mmap` head, `229–243 MB` RSS) | **`46.90 ms`** `short_en`, **`136.60 ms`** `long_en` (`ANE || CPU`), `239 ms` warm boot (`38.00 ms` 3-stage ANE) | `eval_quality_v1` (`N = 1,301`): **`5.07%`** *(raw `6.53%`, norm `5.07%`, `0` non-speech)*; `locked_strat600` (`N = 11,949`): **`4.83%`** *(raw `5.11%`, norm `4.98%`)* |
| **M4 Max — `cohere-nano` `q4` `v2`** (`24L`, `1×24L`) | `292.6 MiB` | **`2,312 / 2,312`** (`100%`) | **`52–68 MB`** peak (`84.8 MiB` `mmap` head, `171–186 MB` RSS) | **`13.45 ms`** `short_en` (**`418.6×`** real-time), **`50.45 ms`** `long_en`, `114 ms` warm boot | `eval_quality_v1` (`--lang en`, `N = 1,301`): **`6.38%`** (`0` non-speech) |
| **iPhone 14 Pro Max (`A16`) — `2.0B q4` `v2`** *(pre-`pw2`-gauge capture)* | `1,275.6 MiB` | **`5,535 / 5,535`** (`100%` ANE) | `0` Jetsam crashes (`≤ 1,280 MiB` budget) | **`149.98 ms`** on `5.855 s` speech (**`39.0×`** RTFx: `6.75` + `56.13` + `87.11 ms`), **`412.7 ms`** warm boot | `0.0%` on `sample_en.wav` (`N = 17`) |

* **Opt-in streaming $\Sigma_X$-GPTQ W4 CoreML export** ([`export/cohere_coreml.py`](../export/cohere_coreml.py)): verified bit-exact `constexpr_lut_to_dense` compilation at **`380 / 380` (`100%`) ANE ops** (`0` CPU, `0` GPU) on the 2-layer verification graph, cutting quantized layer MSE by `> 35%` aggregate (`> 50%` on `l0_ff1_down`) over activation-blind k-means.
* **Decoder bandwidth:** 2-row × 128 B cache-line NEON `vdotq_s32` (`SDOT`) sustains **`231–252 GB/s`** across DRAM-cold decoder matrices on M4 Max P-cores.
* **Live macOS stability:** Solving CoreAudio `±1–3 LSB` warmup pinning + room-noise pause troughs cut stuck-last-word probes from **`10/13` to `0/20`** and cut `eval_quality_v1` (`N = 646`) live `norm_wer_pct` from **`1.39% -> 0.93%`** on Cohere `2.0B q8` (`3.10% -> 2.01%` on Parakeet `q4`).

---

## 1. Architecture: Why Split 92% ANE / 8% P-Core NEON?

`CohereAsrV2ForConditionalGeneration` naturally bifurcates into two workloads with opposite hardware bottlenecks:

1. **Parallel FastConformer Encoder (~92% of parameters):** `48` layers (`d = 1280`) for `2.0B` or `24` layers (`d = 768`) for `Nano`, operating at `80 ms` per 8×-subsampled frame with `SwiGLU`, `RMSNorm`, per-head `q_norm`/`k_norm`, and 1D `RoPE`. Compute-bound across a fixed time window `T`.
2. **Autoregressive GQA Decoder (~8% of parameters):** `8` layers (`2.0B`) or `4` layers (`Nano`) at `d = 1024`, `8Q / 4KV` heads, and `16,384` vocabulary, generating one token at a time (`M = 1`). Memory-bandwidth-bound.

Two ANE hardware realities dictate how we partition and stage the graph ([`docs/ane-hardware.md`](ane-hardware.md)):

* **The `~0.19 ms` dispatch floor:** Every ANE invocation pays `~0.19 ms` of software/firmware round-trip overhead (`~25 µs` IOSurface bind, `~16 µs` firmware queue, `2–3 µs` MMIO doorbell, `~130 µs` embedded RTOS firmware, `~10 µs` completion). Running an autoregressive `M = 1` token loop on ANE would pay `~0.19 ms` per step plus host synchronization; running it as quantized `INT8` GEMV on P-core NEON eliminates dispatch overhead entirely.
* **Software-managed on-chip SRAM scratchpad (`~2 MB` M1 baseline, larger on M3–M5):** ANE intermediate activations reside in a compiler-managed SRAM scratchpad. For multi-head attention, attention maps scale quadratically with `T`: at `T = 112` (`8.96 s` of audio at `80 ms`/frame), attention scores stay comfortably SRAM-resident (`~196 KiB` for 8-head FP16), whereas `T = 264` spills past `2 MB` to DRAM. We cap encoder windows at `T = 112` (`143,360` samples = `8.96 s`) and handle longer audio via quiet-window splitting + `1.0 s` overlap word-LCS merging ([`src/asr/long_audio.cpp`](../src/asr/long_audio.cpp), [`src/asr/transcriber.cpp`](../src/asr/transcriber.cpp)).
* **Staged `3 × 16L` encoder chain (`2.0B`):** Splitting the 48-layer encoder into three 16-layer `.mlmodelc` stages (`encoder_s{0,1,2}_t112.mlmodelc`) keeps cold `ANECompilerService` peak RAM inside iPhone `A16` Jetsam limits while paying only three `~0.19 ms` dispatches per window (`< 0.6 ms` total firmware overhead).

```mermaid
flowchart LR
    Mic["CoreAudio / AUVoiceIO (16 kHz PCM)"] --> Ring["Wait-Free SpscSampleRing (alignas 128, 256 KiB)"]
    Ring --> FE["Fused NEON Frontend (Mel + 8x Conv2D + Horner SiLU)"]
    FE --> B0["FP16 Ping-Pong Buffer 0 (1, 1280, 1, 112)"]
    B0 --> S0["ANE Stage 0 (L0-L15)"]
    S0 --> B1["FP16 Ping-Pong Buffer 1 (1, 1280, 1, 112)"]
    B1 --> S1["ANE Stage 1 (L16-L31)"]
    S1 --> B0
    B0 --> S2["ANE Stage 2 (L32-L47)"]
    S2 --> Dec["P-Core NEON Decoder (mmap Matrix8, 2-Row SDOT)"]
    Dec --> FSM["LiveStream FSM (LocalAgreement-2/3, 0% ANE on silence)"]
```

All ANE weights live inside `CoreML.framework` (`MLComputeUnitsCPUAndNeuralEngine`, public App-Store-legal API) so `aned` maps constant weights outside our process RSS and caches compiled E5 artifacts on disk (`192 ms` warm boot on M4 Max vs `12+ s` for raw in-memory MIL).

---

## 2. Inside M2–M4 Max ANE Silicon: Four Cliffs That Break Naive Exports

While Spencer H. Bryngelson's [`arXiv:2606.22283`](https://arxiv.org/abs/2606.22283) documents M1 (`H13`) RTL with a 4-lane Radix-4 accumulator, José Ignacio Naranjo's M2 (`H14`) FPGA reverse-engineering ([`123-code/Apple-Neural-Engine`](https://github.com/123-code/Apple-Neural-Engine)) revealed a completely redesigned fixed-point MAC accumulator starting on M2.

To verify whether M4 Max (`H16G`, 16 ANE cores) preserves M2's arithmetic, we replayed all **`1,279,395`** stored M2 silicon vectors directly on M4 Max ([`docs/ane-hardware.md`](ane-hardware.md#22-cross-generation-hardware-replay-apple-m4-max-h16g-vs-m2-h14g)):

* **`230,819 / 230,819` (`100%`)** exact `uint16` match across MAC probes, `K = 1..16384` matmuls, convolutions, and epilogue bias/scale.
* **`917,504 / 917,504` (`100%`)** exact `uint16` match across 7 hardware activation LUTs (`relu`, `sigmoid`, `tanh`, `exp`, `gelu`, `silu`, `erf`).
* **Lone difference:** `softplus` over `[10.0, 31.984375]` (`3,584 / 131,072` outputs differ by `+1` ULP before snapping back to `x` at `32.0`), for a **`99.72%`** bit-exact grand total.

That bit-exact M2–M4 Max datapath exposes **four concrete silicon cliffs** that destroy stock Conformer weights unless engineered out structurally.

### Cliff 1: The Q16.16 `±32,768` Sticky-`Inf` MAC Latch

On M2–M4 Max, Stage 2 MAC accumulation runs in a **32-bit signed fixed-point integer** (`LSB = 2^-16`, ties away from zero, bias pre-loaded before products). Its maximum finite magnitude is `2^31 - 1` ticks = **`32,768 - 2^-16`**—**half of IEEE FP16 max (`65,504`)**.

Worse, overflow is **sticky**: if any running prefix sum hits `|S_k| >= 32,768.0`, the accumulator permanently latches to `±Inf` even if subsequent terms would cancel it back to zero. Direct M4 Max `conv1x1` hardware probes confirm:

* Summing `[+40,960, -40,960]` returns **`Inf`**.
* Summing `[+20,480, -20,480]` returns **`0.0000`**.

Originally verified against a deterministic bit-exact Python oracle (historical `python/ane_weights/ane_oracle.py` and `tests/python/test_ane_oracle.py`).

### Cliff 2: Normalization `sum(x^2)` Explosion & `0.25`-Peak `LnGuard`

Standard MIL `layer_norm` / `rms_norm` accumulates `reduce_sum(x * x)` across channel dimension `C`. At `C = 1024`, the sticky latch trips as soon as:

$$\operatorname{RMS}(x) \ge \sqrt{\frac{32{,}768}{1024}} \approx 5.657 \quad \text{or} \quad \max_c |x_c| \ge \sqrt{32{,}768} \approx 181.02$$

Conformer residual streams routinely carry channel activations from `100` to nearly `9,000`. On an unscaled 12-clip LibriSpeech audit (`1,639` frames), raw `sum(x^2)` peaked at **`4.81 × 10^8`** (`max |x| = 8,864.0`), producing **`196,680` sticky-`Inf` LayerNorm failures** (`100%` of evaluations across all 24 layers); a `0 dBFS` spike hit **`8.80 × 10^8`**.

**Mathematical fix (`LnGuard` / peak-guarded `mil_rmsnorm`):** Because LayerNorm and RMSNorm are scale-invariant whenever variance dominates `epsilon`, pre-scale by the channel peak clamped below at `1.0`:

$$\text{scale} = \max\!\big(0.25 \cdot \max_c |x_c|,\; \operatorname{fp16}(1.0)\big), \qquad x_{\text{safe}} = \frac{x}{\text{scale}}$$

Whenever `max |x| > 4.0`, every element satisfies `|x_safe| <= 4.0`, strictly capping `sum(x_safe^2) <= C * 16` (`16,384 < 32,768` at `C = 1024`, `20,480 < 32,768` at `C = 1280`). Clamping `scale >= 1.0` prevents inflating quiet frames relative to the FP16 epsilon floor (`2^-14`). Post-fix, peak `sum(x_safe^2)` drops from `4.81e8` to **`1,601.2`** (`1,505.6` on `0 dBFS` spikes) with **`0` sticky-`Inf` events**.

### Cliff 3: ANE `Q8` `×127` MAC Ceiling, `|x_j| >= 4,096` Input Pre-Scale Cliff (`SWIGLU_DOWN_GAUGE = 16.0`, `PW2_DOWN_GAUGE = 4.0`) & Exact FP16 RoPE

When CoreML emits per-channel symmetric `INT8` weights (`w_c = q_c * s_c`, `q_c ∈ [-127, 127]`), ANE hardware enforces **two** distinct overflow cliffs:

1. **Pre-scale integer MAC accumulation (`±32,768` sequential M2 bound; `|q @ x| = 2,096,128 = 65,504 × 32` M4 Max INT8 ceiling):** Hardware accumulates **unscaled integer products `q_k * x_k` inside Stage 2** and defers `* s_c` until the Stage 4 epilogue:

$$\text{Stage 2 running sum} = \sum_k q_k x_k \approx \frac{1}{s_c} \sum_k w_k x_k$$

If a channel has a small scale `s_c = 0.01`, Stage 2 magnifies the accumulator by `100×` before Stage 4 scales it back down. On M4 Max (`K = 1024`), a canceling probe with `s = 0.01, x = 100` (`|q @ x| = 5,120,000 > 2,096,128`) returns **`Inf`**, while the identical scaled product `s = 1.0, x = 1.0` returns **`0.0000`**. On **Cohere Transcribe 2.0 (`2.0B`, 48L)**, massive activations push `L45.ff1.down` to `fp8_scale = 22,644`, collapsing naive uniform `Q8` to `cos = 0.8999` and `27.1%` WER. Meanwhile, FP16-centroid **`W4_LUT`** (`constexpr_lut_to_dense`) unpacks directly to FP16 weights in the DMA front-end and never triggers the `×127` integer-scale cliff.

2. **Hard per-element input ceiling (`|x_j| < 4,096.0 = 2^12`):** Independent of the MAC sum ceiling, ANE's INT8 conv datapath applies a `2^4 = 16×` FP16 input pre-scale before the MAC (`4,094 × 16 = 65,504 = FP16_MAX`; `4,096 × 16 = 65,536 -> FP16 ±Inf`). On Cohere `2.0B`, quadratic SwiGLU intermediates `silu(g) * u` entering `ff1_down`/`ff2_down` peak at `6,197.5`, poisoning every output channel to `±Inf` on `267 / 598` (`44.6%`) clips in `s1` until healed with an exact power-of-two gauge (`SWIGLU_DOWN_GAUGE = 16.0`: multiply `u` by `1/16 = 2^-4` before `silu(g) * u` and absorb `× 16` into `down_proj.weight`, zero mantissa rounding).

Our `v2` solution—mechanically enforced in [`python/ane_weights/cohere/spec.py`](../python/ane_weights/cohere/spec.py) and [`export/cohere_coreml.py`](../export/cohere_coreml.py)—combines five laws:

1. **3-tier ANE placement (`build_encoder_q4_protection_plan`):**
   * **`FP16`:** Any op with `fp8_scale >= 1000.0` (`COHERE_FP16_ANE_MAC_THRESHOLD`), or any protected/`q8` op with `fp8_scale >= 150.0` (`COHERE_Q8_MAX_SAFE_FP8_SCALE`) (`15` ops in `2.0B q4`, `23` in `2.0B q8`, `7` in `Nano q4`).
   * **`Q8_CHANNEL`:** Protected boundary (`L0`, `L_{N-2}`, `L_{N-1}`), high-kurtosis (`excess_kurtosis >= 20.0`), and isolated rank-1 spike ops (`s_0^2 / ||W||_F^2 >= max(0.12, 3 * MP_edge)`) strictly below `fp8_scale < 150.0` (`34` ops in `2.0B q4` & `q8`, `23` in `Nano q4`; the `48` unprofiled upstream `pw2` ops are tracked explicitly as `None`, never `0.0`).
   * **`W4_LUT` (`group_size = 32`, `enable_per_channel_scale = False`):** General encoder body (`L1..L_{N-3}`). Setting `enable_per_channel_scale = True` emits `constexpr_blockwise_shift_scale` ops that fall back **100% to CPU** (`0/24` ANE ops, `3×` larger, **`7.9×` slower**).
2. **Exact `SWIGLU_DOWN_GAUGE = 16.0` & `PW2_DOWN_GAUGE = 4.0`:** Pre-scales `u` by `2^-4` before `silu(g) * u` (`down_proj.weight * 16`, bias unchanged) and pre-scales Conformer `silu(dw)` by `2^-2` (`pw2.weight * 4`, bias unchanged), eliminating `100%` of `|x_j| >= 4,096` Q8 input overflows while adding `4×` input/MAC headroom across unprofiled `pw2` ops (`0` Inf / `0` NaN across all `5` stress clips / `9` chunks on M4 Max; `5,583 / 5,583` `100%` ANE ops on `2.0B` and `2,312 / 2,312` on `Nano`).
3. **Exact FP16 RoPE table hygiene (`global_config=None` allowlist):** Prevents CoreML's `weight_threshold = 2048` pass from silently INT8-quantizing RoPE `cos_tbl`/`sin_tbl` (`[1, 1, 80, 112] = 8,960` elements), depthwise convs (`l*_dw`), or RMSNorm gammas, verified fail-closed by `audit_compressed_encoder_mil` and `ane-weights cohere-pipeline verify`.
4. **Depth-aware residual exponent gauge (`res_scale = 2.0` on `48L` vs `64.0` on `Nano`):** On 24-layer `Nano`, `res_scale = 64.0` lifts `rms_norm_eps = 2^-32` into normal FP16 (`2^-20`). On 48-layer `2.0B`, attention-sink frames reach `|h| ≈ 6,740`—so `res_scale = 64.0` or even `8.0` overflows `FP16_MAX = 65,504`! Capping 48-layer models at **`res_scale = 2.0`** paired with peak-guarded `mil_rmsnorm` keeps Stage 2 overflow-free (**`ANE cos = 0.99965`**).
5. **Exact `≤ 16×` Q/K subnormal lift (`qk_subnormal_lift_scale`):** Lifts tiny Q/K projections before `q_norm`/`k_norm` by a power-of-two factor capped at `16×` (never `32×`), eliminating subnormal collapse while keeping worst-case `sum(q^2)` well below `32,768`.

```mermaid
flowchart TD
    Op["Encoder Linear / Conv Op"] --> Check1{"fp8_scale >= 1000?"}
    Check1 -- "Yes (MAC overflow risk)" --> FP16["Dense FP16"]
    Check1 -- "No" --> Check2{"Boundary, kurt >= 20, or Rank-1 Spike?"}
    Check2 -- "Yes" --> Check3{"fp8_scale >= 150?"}
    Check3 -- "Yes (Q8 x127 cliff)" --> FP16
    Check3 -- "No (safe Q8 margin)" --> Q8["Per-Channel INT8 (Q8_CHANNEL)"]
    Check2 -- "No (general body)" --> W4["W4_LUT (group_size=32, per_channel_scale=False)"]
```

### Cliff 4: Hardware Activation LUT Drift × Folded-BatchNorm `dw_conv` Gain

Native ANE activation LUTs have coarse piecewise errors (`gelu(0) = -0.000754`, `sigmoid` flattening below `-9.93`, `sigmoid`/`SiLU` peak error `~0.015`). When BatchNorm is folded into a Conformer's depthwise convolution, individual channels acquire huge gains—up to **`660.3×`** (`L22 ch 1023`, Cauchy-Schwarz bound `40,178.0`) and **`283.3×`** (`L1 ch 421`, Cauchy-Schwarz bound `51,322.8 > 32,768`). A `0.015` LUT drift gets amplified `660×`, and spikes overflow the depthwise MAC itself.

Replacing hardware `sigmoid` with `0.5 * tanh(0.5 * x) + 0.5` and pre-scaling any folded depthwise channel with `||w'_c||_1 > 128.0` by `0.125` (restoring `× 8.0` post-conv) cuts the worst-case bound `8×` from `51,322.8` to **`6,415.4 << 32,768`** (`620.32` max observed running sum).

---

## 3. Weight-Space Programming Under the Microscope: What Moved the Needle (and What Didn't)

We ran a brutally honest empirical audit across every weight-space technique we built in [`python/ane_weights/`](../python/ane_weights/README.md). The verdict is stark: **silicon-cliff healing, systems/format compression, and Hessian-aware quantization deliver massive, verifiable wins; clever weight-space tricks without real hardware or corpus attribution mostly Goodhart small dev sets.**

| Technique | Verdict | Verified Empirical Evidence |
| :--- | :--- | :--- |
| **ANE Silicon-Cliff Healing** (`LnGuard`, Cohere `fp8 < 150` Q8 law, `SWIGLU_DOWN_GAUGE = 16.0`, `PW2_DOWN_GAUGE = 4.0`, exact FP16 RoPE, `res_scale = 2.0`, `≤ 16×` Q/K lift, `dw_conv` `1/8`, `tanh` SiLU) | **Proven Win (#1)** | Parakeet: `196,680 -> 0` LN sticky-`Inf`s (`4.81e8 -> 1,601`), `11 -> 0` Q8 overflows. Cohere `2.0B` `v2`: `cos 0.8999` / `27.1%` WER and `267/598` `s1` Q8 `Inf`s -> **`0` Inf / `0` NaN**, **`5,583 / 5,583`** (`100%`) ANE ops, **`4.30%`** OpenASR WER on `eval_quality_v1` (`N = 1,301`), **`4.81%`** (`q8_v2`) / **`4.83%`** (`q4_v2`) on 598-clip `locked_strat600` (`N = 11,949`). |
| **Format + Zero-Copy `mmap` + NEON SDOT** (`cohere_cpu_head_v2` Matrix8, `2-row SDOT`, 2-buf ping-pong) | **Proven Win (#2)** | `-48%` head bytes (`159.1 MiB` 2.0B, `84.8 MiB` Nano), **`-77.6%`** dirty RAM (`267.3 -> 59.9 MiB`), **`60.38 ms`** steady-state (`2.0B q8`), **`20.58 ms`** / **`285×`** RTFx (`Nano q4`). |
| **Streaming $\Sigma_X$-GPTQ W4** ([`export/cohere_coreml.py`](../export/cohere_coreml.py), [`cohere/healing.py`](../python/ane_weights/cohere/healing.py)) | **Proven Numerical Win** | Targets the `-0.46 pp` (`-9.7%` rel, 95% BCa `[-1.00, 0.00]`, `N = 1,301` on `eval_quality_v1` `v2`; `-0.02 pp`, BCa `[-0.16, +0.16]` on `locked_strat600` `N = 11,949`) `q4` vs `q8` quantization error: **`2.80×`** MSE drop (`8.46` vs `23.67`) on anisotropic activations, **`> 35%`** aggregate MSE drop (`> 50%` on `l0_ff1_down`), fixed `O(in_c^2)` streaming RAM, bit-exact `constexpr_lut_to_dense` (**`380 / 380` ANE ops**). |
| **Runtime Overlap + Word-LCS** (`1.0 s` overlap, [`src/asr/long_audio.cpp`](../src/asr/long_audio.cpp)) | **Proven Corpus Win** | Largest paired-bootstrap multi-corpus WER gains (`N = 2,677–4,564`): `mls-fr` `10.93% -> 7.63%` (**`-3.29 pp` `[-6.34, -0.59]`**), `mls-es` `3.84% -> 2.24%` (**`-1.60 pp` `[-3.16, -0.22]`**). |
| **Exact Algebraic Gauges** (`center_residual_nullspace`, `mha`, `pre_ln`, `QuaRot`, `Q8` row clipping) | **Cosmetic / Rolled Back** | `balance_conv_bn_gauge` cleanly capped `max_folded_dw_l1` (`903.47 -> 16.00`), but all other exact gauges yielded `0.00%` WER delta. Static residual scaling under `ln_guard = "l0"` hit a hard `25.9 dB` dynamic-range limit (`19` sticky-`Inf`s, `471k` subnormals) and was rolled back. Q8 clipping touched `2/140` rows (`0` WER delta). |
| **Small-Set CMA-ES Head Search & 48-Clip STE Distill** | **Goodharted / Rolled Back** | CMA-ES validation WER stayed flat (`5.18% -> 5.18%`, `N = 251`), inflated `||joint.pred|| / ||joint.enc||` (`0.527 -> 0.654`), regressed commit lag (`+63 ms`), and forced manual counter-patches. Naive weight-only scaling on massive-sink decoder channels (`dec.0` ch `2743`, `h_mid = 2,258.1`) *worsened* logits (`0.0803 -> 0.1977`), whereas activation-aware scaling cut error `-19%` (`0.0652`). Local 48-clip STE distillation regressed loss (`334.59 -> 338.36`) and rolled back. |

Two hard lessons became mechanical rules in [`ane-weights cohere-pipeline`](../python/ane_weights/cohere/pipeline.py) and [`CODING_RULES.md`](../CODING_RULES.md):

1. **Five atomic promotion gates:** Every Cohere export stages into a temp directory and promotes `--out` only if all five gates pass: (1) immutable `model.stock.safetensors` provenance, (2) control-token vitality (catching untrained tokens like `<|nopnc|>`/`<|nospeech|>` that sit at `cos +0.86–0.88` to unused `<|spltoken*|>` rows), (3) `fp8_scales` key-match & `FP16`/`Q8` MAC law enforcement, (4) `cpu_head_v2` allowlist + `100%` ANE `MLComputePlan` + Jetsam byte budget (`≤ 1,280 MiB` `2.0B q4` / `≤ 330 MiB` `Nano q4`), and (5) `≤ 1.15×` memory-amplification, zero-alloc scratch, and paired-bootstrap 95% CI gating.
2. **Never hardcode vocabulary token IDs:** An audit of legacy export code caught a magic index `7955` intended for `'!'` that actually pointed to Greek `'ό'` (`U+03CC`; real `'!'` was `8020`). Every special and punctuation token ID is now resolved from the bundle's tokenizer and round-trip verified at export time.

---

## 4. Cutting Dirty RAM by 77.6% (`267.3 -> 59.9 MiB`) and Sustaining `231–252 GB/s` on NEON

Getting the encoder onto ANE solved only half the systems problem. Initially, `ane-dictate` held **`267.3 MiB`** of dirty memory in the caller process and spent **`59.2 ms`** of a `99.7 ms` `short_en` pass inside the CPU decoder (`71%` of total latency on iPhone `A16`). Five targeted changes cut dirty footprint by **`-77.6%`** to **`59.9 MiB`** and dropped steady-state latency from `99.7 ms` to **`60.38 ms`** in that intermediate `v2` pass (`20.58 ms` / `285×` real-time on historical `Nano q4`; subsequent runtime + `v3 Q4_b64` work lowered `2.0B` further to `46.75 ms` in the headline table above):

1. **Zero-copy read-only `mmap` (`MappedFile` + `Matrix8View`):** In [`src/asr/cohere/cohere_cpu.hpp`](../src/asr/cohere/cohere_cpu.hpp), `cpu_head.safetensors` (`159.1 MiB` for `2.0B`, `84.8 MiB` for `Nano`, already `-48%` smaller than v1 FP16 by pre-quantizing to per-row `I8` + `F32` scales plus a `22`-token exact `F32` `SpecialEmbedTable` with zero dead `aux_ctc` weights) is mapped read-only with POSIX `mmap`. Both `int8_t` weight rows and 4-byte-aligned `float` scale vectors point directly into the mapping (`CohereMatrix8::view()` -> `simd::Matrix8View`). Clean file-backed VM pages stay completely out of macOS/iOS dirty `phys_footprint` and are reclaimable under memory pressure.
2. **Native FP16 cross-KV projections & prefill pruning:** Encoder cross-attention keys/values are projected into compact FP16 caches once per utterance rather than re-expanded in FP32.
3. **Fused L2-resident 8× Conv2D subsampler + Horner NEON `SiLU`:** In [`src/asr/cohere/cohere_cpu.cpp`](../src/asr/cohere/cohere_cpu.cpp) and [`src/asr/dsp_frontend.hpp`](../src/asr/dsp_frontend.hpp), `conv0 -> SiLU -> dw1` and `pw1 -> bias+SiLU -> dw2` execute in 16-channel L2-resident tiles across P-core lanes, eliminating full-tensor DRAM intermediates. `fast_silu_f32x4` computes `x / (1 + exp(-x))` using a range-reduced degree-5 Horner polynomial in pure NEON (`< 2 × 10^-6` max absolute error, `NaN`-preserving).
4. **2-buffer CoreML FP16 ping-pong + zero-RAM warmup:** Rather than allocating `K + 1` planar `[1, enc_hidden, 1, 112]` FP16 IOSurfaces for the 3-stage `2.0B` encoder, [`CohereBucketChain`](../src/asr/cohere/cohere_coreml.mm) allocates **exactly 2 ping-pong buffers** (`io_bufs[0]` and `io_bufs[1]`), alternating Stage 0 (`0 -> 1`), Stage 1 (`1 -> 0`), and Stage 2 (`0 -> 1`). A 1-shot load-time warmup pass reuses the exact same buffers (`0` extra RAM) so the user's first utterance never pays cold E5RT/ANE wake latency.
5. **2-row × 128 B NEON `vdotq_s32` (`SDOT`) + lock-free `LaneTeam`:** Decoding 2.0B streams `~128 MiB` of cold INT8 weights per token through `ffn_gu` (`6144×1024`), `ffn_down` (`1024×3072`), and `lm_head` (`16384×1024`). Wide 4- or 8-row kernels split hardware L2 prefetch streams across too many pointers; a 1-row kernel doubles L1D `x`-vector traffic. [`dot_rows2_r2`](../src/asr/int8_gemv.cpp) processes **2 rows × 128 bytes** (exactly one Apple Silicon cache line per loop iteration, 8 `vdotq_s32` ops per row): halving `x`-vector loads while keeping only 2 contiguous streams per core (`12` streams across 6 P-cores) so the L2/DRAM prefetcher stays locked, sustaining **`231–252 GB/s`** on M4 Max. Worker lanes coordinate through a strictly lock-free `std::atomic` `LaneTeam` barrier ([`src/asr/lane_team.cpp`](../src/asr/lane_team.cpp)) with a 3-stage adaptive wait (`100 µs` `cntvct_el0` + `isb` spin -> `32` `std::this_thread::yield()` -> `seq_cst` Dekker park via `os_sync_wait_on_address` on macOS 14.4+ / iOS 17.4+, with `EVFILT_USER` kqueue fallback), preventing spin-convoys under heavy background load with zero mutexes and zero sleep calls.

---

## 5. Zero-Lock Real-Time Systems: From CoreAudio Dither to Physical A16 iPhone Hardware

Latency averages mean nothing if a lock stalls the audio thread, a slow IPC client hangs the daemon, or the last word of every sentence refuses to type.

### Mechanically Enforced Lock-Free C++17 & Downward DAG

[`CODING_RULES.md`](../CODING_RULES.md) and [`tests/python/test_coding_rules.py`](../tests/python/test_coding_rules.py) statically enforce three invariants on every commit:

* **Zero locks or blocking primitives** across `src/`, `tools/`, and `tests/` (`std::mutex`, `std::condition_variable`, `os_unfair_lock`, `dispatch_semaphore_t`, etc. fail CI immediately).
* **Strict downward physical DAG:** `src/core/` (`0` Apple framework headers) -> `src/ane/` (`fp16` and `safetensors` carry `0` private `_ANE*` symbols) -> `src/asr/` -> `src/ffi/dictate_ffi.h` (pure C99/C11 Hourglass ABI for Swift/iOS) / `src/platform/` & `src/daemon/` -> `src/cli/`.
* **Compile-time real-time verification:** [`SpscSampleRing`](../src/core/spsc_queue.hpp) (`65,536` floats = `256 KiB` ≈ `4.1 s` at `16 kHz`) isolates producer (`write_`, `dropped_`) and consumer (`read_`) onto separate **`alignas(128)`** Apple Silicon cache lines, drops and counts overflow without blocking, and annotates hot audio paths with `DICTATE_NONBLOCKING` (`[[clang::nonblocking]]` under `-Werror -Wfunction-effects`).
* **Bounded non-blocking `kqueue` IPC reactor:** [`ipc::ClientReactor`](../src/daemon/ipc.hpp) multiplexes up to `8` concurrent `AF_UNIX` peers (`4 KiB` request cap, `1 MiB` reply cap, strict `2 s` per-phase trickle deadlines, `0` idle polling via `next_timeout`) so a stalled or slow-trickle client can never block hotkey or dictation events.

### Post-Mortem: The macOS Stuck-Last-Word Bug (`10/13 -> 0/20` Stuck)

Offline WAV benchmarks passed for weeks while live macOS microphone dictation repeatedly left the last word of a sentence sitting in the HUD until the user manually pressed Stop. Tracing real CoreAudio captures exposed **five compounding defects** in [`src/core/stream.cpp`](../src/core/stream.cpp):

1. **CoreAudio `±1–3 LSB` startup dither + `20 ms` HPF fade-in:** Real hardware audio queues do not start at exact digital `0.0`; they emit `±1–3 LSB` dither (`~6 × 10^-5` RMS `> 10^-6`) during warmup. That bypassed `leading_mute_offset()` and pinned `env_floor_rms_` at `~6 × 10^-5`, causing `model_pause_quiet()` to reject real `-45` to `-35 dBFS` room noise as active speech forever.
2. **Unsteady room-noise troughs:** HVAC, breathing, or distant traffic (`CV >= 0.5`) pulled the `60 ms` `noise_floor()` trough far below true ambient level, breaking both `floor_cap` and `wake_cap`.
3. **Acoustic tail overshoot:** Measuring `full_level` over `[word_end, window_len)` poisoned pause detection for `1.5–2.5 s` whenever alignment placed `word_end` `150–450 ms` before a fricative or vowel tail decayed.
4. **No acoustic-VAD-independent release bound:** Under AGC gain-pumping or loud background audio, a mature, stable trailing word had no bounded time-based fallback release.
5. **`finish_with()` untimed fallthrough:** Falling through to untimed `finish(join_words(...))` when `TimedWords::says_nothing()` fired risked dropping held pending words.

Fixing all five—and restoring confidence-gated active stability (`>= 0.90` confidence + confident follower commits at `160 ms` `fast_horizon` with `LocalAgreement-2`; unsure words wait `400 ms` `right_horizon` with `LocalAgreement-3`)—produced immediate, measured gains:

* **Stuck macOS last-word probes:** **`10/13` -> `0/20`** on both Cohere `2.0B` and Parakeet `q4`.
* **Live `norm_wer_pct` on `eval_quality_v1` (`N = 646`):** **`1.39% -> 0.93%`** on Cohere `2.0B q8` (`3.10% -> 2.01%` on Parakeet `q4`).
* **Permanent regression gate:** [`tests/python/test_live_final_word_gate.py`](../tests/python/test_live_final_word_gate.py) runs the compiled `eval-stream` binary on `sample_en.wav` plus a synthesized **`80 ms ±2 LSB` warmup + `-40 dBFS` room-noise `+2.0 s` pause** variant, proving the final word (`"gospel"`) commits `1,935–2,095 ms` before hard stop (`0.0%` OpenASR WER at `N = 17`, `0` seam stutters, `160–320 ms` `last_word_lag_ms`).

### Physical A16 iPhone Hardware: `AUVoiceIO` Engine Teardown & `0x8BADF00D`

Shipping the exact same C++17 CoreML core inside an iOS host app (communicating with a `< 77 MB` Jetsam-capped Keyboard Extension over bounded loopback IPC) uncovered an iOS-only hardware failure invisible in simulators: **`0x8BADF00D` MainActor watchdog deadlocks** during `AUVoiceIO` route recovery and teardown.

Symbolicated crash logs from physical iPhone (`A16`) hardware showed a classic **AB-BA deadlock** between MainActor and AVFAudio's internal `"engine"` serial queue:

* **Thread 0 (MainActor):** `startGraph(forceFreshEngine:)` -> `NSNotificationCenter.removeObserver` -> `_Block_release` -> `-[AVAudioEngine dealloc]` -> `_dispatch_sync_f_slow` waiting on AVFAudio's `"engine"` queue.
* **AVFAudio `"engine"` queue:** `AVAudioEngineImpl::IOUnitConfigurationChanged()` -> `_CFXNotificationPost` -> `-[NSOperation waitUntilFinished]` waiting on `OperationQueue.main` (Thread 0).

Registering `AVAudioEngineConfigurationChange` on `queue: .main` with a closure that strongly captured `AVAudioEngine` guaranteed that tearing down the engine during an `AUVoiceIO` route switch deadlocked the main thread until SpringBoard killed the app with `0x8BADF00D`.

The fix is structural: register all `AVAudioEngine` lifecycle observers with **`queue: nil`**, identify observed engines by `ObjectIdentifier` (zero strong `AVAudioEngine` capture inside observer blocks), hop asynchronously onto `@MainActor`, move blocking `AVAudioSession.setActive(...)` off `@MainActor`, and verify every audio edit with a physical-hardware `--test-live-mic` smoke gate covering both `voice_isolation: true` (`AVAudioSessionModeVoiceChat`, `48 kHz`) and `voice_isolation: false` (`AVAudioSessionModeMeasurement`, `48 kHz`)—passing **`15/15` running checks**, **`0` unrecoverable stops**, **`0` non-finite samples**, and **`0` crashes** on physical `A16` silicon.

---

## 6. Pitfalls & Gotchas Reference Table

| Area | Symptom | Root Cause | Mechanical Guard / Fix |
| :--- | :--- | :--- | :--- |
| **ANE MAC (M2–M4 Max)** | Silent `Inf` corruption on canceling dot products or norms (`4.81e8` -> `196,680` failures) | 32-bit Q16.16 accumulator sticky-latches at `±32,768` (`2^15`), half of FP16 max | `scale = max(0.25 * peak, 1.0)` `LnGuard` / `mil_rmsnorm` + historical `ane_oracle.py` |
| **ANE `INT8` (`Q8`)** | Cohere `2.0B` `Q8` collapses to `cos = 0.8999`, `27.1%` WER, or `267/598` `s1` `Inf`s | Stage 2 accumulates `q * x` (`×127`, M4 ceiling `2,096,128 = 65,504 × 32`) *before* `* s_c`, AND applies `16×` input pre-scale (`|x_j| >= 4,096 -> Inf`); global Q8 also quantizes RoPE `mul_*_y_0` | Promote `fp8 >= 1000` / protected `fp8 >= 150` to `FP16`, apply `SWIGLU_DOWN_GAUGE = 16.0` & `PW2_DOWN_GAUGE = 4.0`, use `global_config=None` allowlist ([`spec.py`](../python/ane_weights/cohere/spec.py), [`cohere_coreml.py`](../export/cohere_coreml.py)) |
| **CoreML `W4_LUT`** | `0/24` ANE ops, `3×` larger bundle, `7.9×` slower | `enable_per_channel_scale = True` emits `constexpr_blockwise_shift_scale` -> `100%` CPU fallback | Enforce `enable_per_channel_scale = False` + `MLComputePlan` `100%` ANE gate |
| **48L Residual Gauge** | Stage 2 `FP16` overflow on `2.0B` when reusing `Nano`'s `res_scale = 64.0` | `48L` sink frames reach `|h| ≈ 6,740`; `64 × 6,740 >> 65,504` | Cap `48L` at `res_scale = 2.0` + peak-guarded `mil_rmsnorm` (`cos = 0.99965`) |
| **ANE SRAM Cliff** | Latency cliff on long encoder windows (`T = 264`) | Attention maps exceed `~2 MB` on-chip SRAM and spill to DRAM | Cap bucket at `T = 112` (`8.96 s`) + `1.0 s` quiet-window overlap word-LCS |
| **Untrained Tokens & Magic IDs** | `punctuate=False` garbage output or `'!'` calibrated onto Greek `'ό'` (`7955` vs `8020`) | `<|nopnc|>`/`<|nospeech|>` sit at init floor (`cos 0.86–0.88` to unused rows); hardcoded indices drift | `validate_control_token_vitality` gate + vocab-resolved token IDs only |
| **CoreAudio Live Pause** | Last word stays stuck in buffer until manual Stop (`10/13` fails) | `±1–3 LSB` warmup dither (`~6e-5` RMS) + HPF fade-in pins `env_floor_rms_` below `-40 dBFS` room noise | Room-floor-aware pause settling + [`test_live_final_word_gate.py`](../tests/python/test_live_final_word_gate.py) |
| **iOS `AUVoiceIO` Teardown** | `0x8BADF00D` MainActor watchdog crash on route change | `removeObserver` releases `AVAudioEngine` on MainActor while `"engine"` queue synchronously posts to `OperationQueue.main` | Always `queue: nil` + `ObjectIdentifier` + async hop; verify via physical `--test-live-mic` |
| **iOS Keyboard `.appex`** | Jetsam kill at `ActiveHard ~77 MB` | CoreML encoder or `WKWebView` + embeddings stacked inside extension process | Run CoreML encoder in host app (`0` Jetsam crashes for `2.0B q4`); evict caches before mic launch |
| **Apple Silicon False Sharing** | Unnecessary cross-core cache invalidations on RT audio ring | `alignas(64)` shares a single 128-byte Apple Silicon L1/L2 cache line between producer and consumer | Use `alignas(128)` between producer and consumer atomics ([`spsc_queue.hpp`](../src/core/spsc_queue.hpp)) |

---

## 7. Reproduce & Verify Locally

```sh
# 1. Verify zero-lock C++17 rules, downward DAG, and Markdown link integrity
python3 tests/python/test_coding_rules.py

# 2. Verify ANE Q8 SwiGLU K=16 gauge (real ANE), FP16 RoPE hygiene, GPTQ & statistical gates
uv run pytest \
  tests/python/test_ane_q8_swiglu_gauge.py \
  tests/python/test_cohere_q8_hygiene.py \
  tests/python/test_cohere_export_gptq.py \
  tests/python/test_stats_eval_mil_eternal_laws.py

# 3. Verify macOS live final-word flush under CoreAudio +-2 LSB warmup + -40 dBFS room noise
uv run pytest tests/python/test_live_final_word_gate.py -v

# 4. Run Cohere 2.0B Q4 latency & 67-clip SNR-sweep benchmarks on M4 Max
python3 bench/latency.py --backend cohere-coreml --precision q4
uv run ane-weights eval quality --snr-sweep \
  --model "$HOME/Library/Application Support/ane-dictate/cohere" \
  --configs cohere-coreml:q4:batch cohere-coreml:q4:live

# 5. Fast audit of a stock Cohere checkpoint against all ANE hardware & vitality laws (1-6 s)
uv run ane-weights cohere-pipeline --model <path/to/cohere-stock-dir> --dry-run
```

---

## Credits & References

* **M2 Bit-Exact Silicon & FPGA Numerics:** José Ignacio Naranjo — [`123-code/Apple-Neural-Engine`](https://github.com/123-code/Apple-Neural-Engine) and [*Rebuilding the M2 Neural Engine's Arithmetic on a $25 FPGA*](https://joseignacio.vercel.app/m2-neural-engine-fpga).
* **M1 RTL & System Dispatch Analysis:** Spencer H. Bryngelson — [*Apple Neural Engine: Architecture, Programming, and Performance* (`arXiv:2606.22283`)](https://arxiv.org/abs/2606.22283).
* **Native ANE Container & Runtime Tooling:** Paolo Anzini — [`paoloanzn/ane-native`](https://github.com/paoloanzn/ane-native).
* **Base Speech Weights:** Cohere Labs — [`CohereLabs/cohere-transcribe-2.0`](https://huggingface.co/CohereLabs/cohere-transcribe-2.0) (Apache-2.0).
* **Companion Technical Manuals in This Repo:** [`docs/ane-hardware.md`](ane-hardware.md), [`docs/cohere-transcribe-architecture.md`](cohere-transcribe-architecture.md), [`docs/weight-optimization.md`](weight-optimization.md), and [`CODING_RULES.md`](../CODING_RULES.md).
