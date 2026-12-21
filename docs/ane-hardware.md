# Apple Neural Engine (ANE): Hardware Architecture, Numerics & Runtime Reference

This manual documents the execution model, fixed-point / FP16 MAC datapath, quantization encodings, numerical failure cliffs, and runtime trade-offs of the Apple Neural Engine (ANE), grounded strictly in:

1. **M1 (H13) RTL & System Architecture:** Spencer H. Bryngelson, [*Apple Neural Engine: Architecture, Programming, and Performance* (`arXiv:2606.22283`)](https://arxiv.org/abs/2606.22283).
2. **M2 (H14) Bit-Exact Silicon & FPGA Numerics:** José Ignacio Naranjo — [`123-code/Apple-Neural-Engine`](https://github.com/123-code/Apple-Neural-Engine) (`docs/numerics.md`, `oracle/m2_mac.py` — 296,323 FPGA/silicon-verified outputs including ~221k silicon vectors) and [*Rebuilding the M2 Neural Engine's Arithmetic on a $25 FPGA*](https://joseignacio.vercel.app/m2-neural-engine-fpga).
3. **M4 Max (H16G) Silicon Replay & `ane-dictate` Audits:** Bit-for-bit hardware replay of all **1,279,395** stored M2 vectors from `123-code/Apple-Neural-Engine` on `Apple M4 Max` (`h16g`, 16 ANE cores, macOS `27.2.1`, `aneforge 0.5.0`) plus full-encoder telemetry captured via historical `python/ane_weights/ane_oracle.py` and `python/ane_weights/audit_ane.py` on Parakeet TDT 0.6B v3.

---

## 1. Hardware Execution Model & Memory Hierarchy

### 1.1 Software-to-Silicon Dispatch Stack

The ANE executes static, pre-compiled compute graphs packaged inside Mach-O task descriptor binaries (`0xbeefface` header magic, static control-flow task descriptors in `__TEXT,__text`):

`Application (CoreML / _ANEClient) -> CoreML Cost Planner -> e5rt -> aned (compiles MIL -> Mach-O, signs, maps weights) -> Kernel Driver (DART IOMMU / doorbell MMIO) -> ARM RTOS Firmware (8 priority queues) -> ANE Silicon (MAC Cores + Planar Engine + Epilogue + SRAM + DMA)`

* **`aned` isolation:** Only `aned` communicates directly with the ANE kernel driver (`H11ANE` / `H1xANE`). Under CoreML, `aned` caches compiled E5 artifacts on disk and maps constant weights in the daemon process rather than the caller's RSS.
* **Static control flow & shared-weight MultiFunction buckets:** Task descriptors inside `__TEXT,__text` encode fixed tensor geometries and tile dependencies. Dynamic shapes are unsupported natively; `ane-dictate` compiles discrete buckets `T ∈ {32, 112}` in `cohere-coreml` (`export/cohere_coreml.py`), optionally merged into shared-weight CoreML MultiFunction `.mlmodelc` stages (`--multifunction`, macOS 15+ / iOS 18+, `1×` disk blob, `100%` ANE placement on both `t32` and `t112`). Historical Parakeet configs used `T ∈ {32, 64, 112}` (`parakeet-coreml`) and `T ∈ {32, 112}` (`parakeet-ane`).

### 1.2 Compute Tiles, Planar Engine & On-Chip SRAM Scratchpad

| Generation | Compute Cores | Accumulators / Core | Output Rate / Cycle | On-Chip SRAM Scratchpad |
| :--- | :--- | :--- | :--- | :--- |
| M1 (H13) | 4 (8 on M1 Pro/Max) | 8 | 4 `fp16` or 8 `int8` ch (`c mod 4` round-robin) | `~2 MB` (`64` banks × `16 B` granules) |
| M3–M5 | Scales up to 16 (M5) | 8+ | 4 `fp16` / 8 `int8` per core | Larger (`4.72 MB` measured on M5) |

* **Compute array vs. planar engine:** Dense convolutions and matrix multiplications execute on the systolic/MAC compute cores, while a separate **planar engine** handles element-wise arithmetic, reductions, pooling, and softmax, overlapping asynchronously with MAC tile execution.
* **Software-managed SRAM scratchpad:** Intermediate activations live in a compiler-managed on-chip SRAM scratchpad (`~2 MB` on M1, larger on M3–M5; 64 banks × 16-byte granules) explicitly staged by DMA engines. Unlike general-purpose caches, working sets that exceed SRAM capacity spill back to system DRAM.

#### Attention-Map SRAM Residency (`T = 112` vs. `T = 264`)

For Parakeet TDT's 8-head (`H = 8`, `D = 128`) relative-position multi-head attention, the FP16 attention logit and boundary matrices scale quadratically with sequence length `T`:

| Chunk Bucket | `scores` Shape (`fp16`) | `scores` Size | `bd_full` Shape (`fp16`) | `bd_full` Size | SRAM Residency (`~2 MB` baseline) |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `T = 32` | `[1, 8, 32, 32]` | `16,384 B` (`16 KiB`) | `[1, 8, 32, 63]` | `32,256 B` (`31.5 KiB`) | Resident |
| `T = 64` | `[1, 8, 64, 64]` | `65,536 B` (`64 KiB`) | `[1, 8, 64, 127]` | `130,048 B` (`127 KiB`) | Resident |
| `T = 112` | `[1, 8, 112, 112]` | `200,704 B` (`196 KiB`) | `[1, 8, 112, 223]` | `399,616 B` (`~390.25 KiB`) | Resident (`<< 2 MB`) |
| `T = 264` | `[1, 8, 264, 264]` | `1,115,136 B` (`~1.06 MiB`) | `[1, 8, 264, 527]` | `2,226,048 B` (`~2.12 MiB`) | **Spills to DRAM** (`> 2 MB` cliff) |

`ane-dictate` caps ANE chunk size at `ane_max_chunk_samples = 140,800` (`8.8 s` at `16 kHz` -> `881` mel frames -> `111` 8×-subsampled FastConformer frames `<= 112`) so that both `[1, 8, 112, 112]` (`196 KiB`) and `[1, 8, 112, 223]` (`390.25 KiB`) remain comfortably SRAM-resident and avoid the `T = 264` off-chip spill cliff.

### 1.3 Hardware DMA Weight Unpacker

Weights are **not** stored inside the compute-tile SRAM permanently; DMA engines stream weight tiles directly from DRAM on every dispatch and unpack compressed formats inline on the fly (Bryngelson 2026; Naranjo `m2-neural-engine-fpga`):

1. **Dense FP16 (`dtype=1`):** Raw IEEE 754 binary16 weights streamed at full 16-bit bandwidth.
2. **1-bit Sparse Mask:** Zero-skipping bitmask representation (`1.55–1.64×` speedup measured on M1).
3. **4-bit LUT (`dtype=11`):** 4-bit indices unpacked through a 16-entry FP16 lookup table directly in the DMA/unpacker front-end (`2.37×` speedup measured on M1).
4. **Per-Channel Symmetric INT8 (`dtype=4`):** 8-bit signed integer weights paired with an FP16 per-output-channel post-scale factor `s_c` applied in the epilogue (see §2 & §3.3).

### 1.4 Dispatch Floor (`~0.19 ms`) & Workload Partitioning

Every ANE dispatch incurs a fixed software/firmware round-trip floor of **`~0.19 ms`** on M1 (~98% non-compute overhead for small graphs):

| Dispatch Phase | Measured Latency (M1) |
| :--- | :--- |
| User copy / IOSurface bind | `~25 µs` |
| Firmware request queue | `~16 µs` |
| MMIO doorbell ring | `2–3 µs` |
| Embedded RTOS firmware round-trip | `~130 µs` |
| Completion signaling | `~10 µs` |
| **Warm per-dispatch floor** | **`~0.19 ms`** |
| Cold idle wake (`> 5 s` idle power-gating) | **`~260 ms`** |

**Architecture implication in `ane-dictate`:**
* **Fused Encoder on ANE:** All `24` FastConformer encoder blocks (`9`-tap depthwise convolution, `KERNEL = 9` + RelPos MHA + Macaron SiLU FFNs + LayerNorms) plus the encoder projection **`joint.enc`** (`Linear(1024 -> 640)`) are fused into a **single monolithic ANE dispatch** per audio window (`T ∈ {32, 64, 112}` in `parakeet-coreml`, `{32, 112}` in `parakeet-ane`). One dispatch pays the `~0.19 ms` overhead once instead of per-layer (`24 × ~0.19 ms` would add `~4.6 ms` of empty firmware overhead before touching a single MAC).
* **Autoregressive Decoder on P-Core L2 NEON (`int8_gemv.cpp`):** The autoregressive decoder (`Cohere` 8L GQA `d=1024`, `vocab=16,384`; historically Parakeet's 2-layer TDT LSTM predictor) runs step-by-step at `batch = 1` (plus `K <= 42` prefix-draft verification). CoreML cannot execute autoregressive state loops on ANE without host synchronization + `~0.19 ms` ANE re-entry per token, and `M = 1` decode is DRAM/cache-bandwidth bound rather than compute-bound. Instead, [`src/asr/int8_gemv.cpp`](../src/asr/int8_gemv.cpp) and [`src/asr/q4_b64_gemv.cpp`](../src/asr/q4_b64_gemv.cpp) execute zero-spill `4×4` `Matrix8` (`vdotq_s32`) and zero-`vsub` block-64 `Matrix4` (`Q4_b64`, `cohere_cpu_head_v3`) on [`src/asr/lane_team.cpp`](../src/asr/lane_team.cpp) using a single `n_lanes_` (`perf_lanes()` clamped `1..8` — all P-cores on multi-cluster M-series, P+E cores on 2P+4E iPhones), with `static_gemv_` (`is_homogeneous_pcore_team(n_lanes_)`) choosing contiguous static row slices on homogeneous P-core M-series vs dynamic work-stealing on heterogeneous P+E iPhones, paired with `MappedFile` page-cache prefault/advice and fused Horner NEON softmax.

---

## 2. Exact MAC Datapath: M1 (H13 Paper) vs. Measured M2+ Silicon (H14+)

While Bryngelson (2026) documents M1 (`H13`) RTL behavior with a narrow floating/Radix-4 alignment accumulator, Naranjo's FPGA reverse-engineering and 296,323-output silicon verification on M2 (`H14`, matching our M4 Max `H16G` oracle probes) revealed a **completely redesigned fixed-point accumulator** starting on M2+.

### 2.1 Side-by-Side Comparison: M1 (H13 Paper) vs. Measured M2+ Silicon (H14+)

| Datapath Stage | M1 (`H13`, Bryngelson 2026 Paper) | Measured M2+ Silicon (`H14+`, `123-code/Apple-Neural-Engine` + `ane_oracle.py`) |
| :--- | :--- | :--- |
| **Input Denormals** | Flushed to `0` on MAC input | **Preserved** on MAC input with unbiased exponent $E_a = \max(\text{exp\_bits} - 15,\,-14)$ |
| **Multiplier & Product Grid** | `fp16 * fp16` rounded half-to-even | Exact `fp16 * fp16`: **dropped to `0`** if $E_a + E_b < -16$ (alignment shift $> 20$); otherwise rounded to **$2^{-16}$** (`1/65536`) grid with **ties away from zero** |
| **Bias Injection** | Added in reduction pipeline | `bias` is rounded to **$2^{-16}$** (ties away from zero) and **pre-loaded into the accumulator before products** |
| **Accumulator Architecture** | 4-lane Radix-4 left-to-right accumulator with **`12`-bit alignment window** (terms shifted $\ge 12$ bits drop) | **Single 32-bit signed fixed-point integer** (`sign + 31` magnitude bits, LSB $= 2^{-16}$, max representable finite magnitude $32768 - 2^{-16}$) |
| **Catastrophic Cancellation Probe** | `[B, -B, 1] * 16 = 4.0` for $B \ge 4096$ (`4096` shifts `1.0` beyond 12-bit alignment in lanes); `4096 + 1024 * 1 = 5116` | `[B, -B, 1] * 16 = 16.0` at $B = 4096$ (exact fixed-point representation at $2^{-16}$ LSB); `4096 + 1024 * 1 = 5120` |
| **Sticky Running Overflow** | FP16 saturation / standard float range | **Sticky latch at $\lvert\text{acc}\rvert \ge 2^{31}\text{ ticks} = 32{,}768.0$** ($2^{15}$), **half of FP16 max `65,504`** |
| **Output FP16 Rounding** | IEEE round-half-to-even | **Round-half-away-from-zero** (`2048 + 1 -> 2050`, `2052 + 1 -> 2054`) |
| **`NaN` & `Inf` Propagation** | Any `NaN` -> `+Inf` | `NaN` preserves its own sign (`+NaN -> +Inf`, `-NaN -> -Inf`); **`-NaN + Inf -> +0`** |

### 2.2 Cross-Generation Hardware Replay: Apple M4 Max (`h16g`) vs. M2 (`h14g`)

Replaying every stored input vector from [`123-code/Apple-Neural-Engine`](https://github.com/123-code/Apple-Neural-Engine) (`silicon/vectors/`) directly on **Apple M4 Max (`h16g`, 16 ANE cores, macOS `27.2.1`, `aneforge 0.5.0`, `opt=0`)** establishes directly that the M2 fixed-point MAC accumulator and epilogue rules hold unchanged on M4 Max:

| Vector Suite | Outputs Replayed | M4 Max vs. M2 Exact (`uint16`) | M4 Max vs. Oracle Exact | Max ULP Diff |
| :--- |---:|---:|---:|---:|
| Probes (`m2_probes`: cancellation, denorm, NaN, ties) | `54` | **`54 / 54`** | `54 / 54` | `0` |
| `K=1` products (`k1`, `small_w`, `denorm`) | `196,608` | **`196,608 / 196,608`** | `196,608 / 196,608` | `0` |
| Matmuls `K=2..16384` + summation order | `12,805` | **`12,805 / 12,805`** | `12,805 / 12,805` | `0` |
| Convolutions (`1x1`, `3x3 s1/s2`, `depthwise`) | `11,776` | **`11,776 / 11,776`** | `11,776 / 11,776` | `0` |
| Epilogue (`epi_bias*`, `epi_scale*`, `open_questions`) | `9,576` | **`9,576 / 9,576`** | `9,576 / 9,576` | `0` |
| **Subtotal — MAC, Matmul, Conv & Epilogue** | **`230,819`** | **`230,819 / 230,819` (100%)** | **`230,819 / 230,819`** | **`0`** |
| 7 Activation LUTs (`relu`, `sigmoid`, `tanh`, `exp`, `gelu`, `silu`, `erf`, standalone + fused) | `917,504` | **`917,504 / 917,504` (100%)** | `917,504 / 917,504` | `0` |
| `softplus` LUT (standalone + fused `65,536 × 2`) | `131,072` | `127,488 / 131,072` (`3,584` diff) | `127,488 / 131,072` | **`+1` ULP** |
| **Grand Total** | **`1,279,395`** | **`1,275,811 / 1,279,395` (`99.72%`)** | `1,275,811 / 1,279,395` | `1` |

All `230,819` MAC/bias/scale outputs and all `917,504` outputs across the 7 activation LUTs match M2 (`h14g`) bit-for-bit on M4 Max (`h16g`). The lone difference is `softplus` over `0x4900` (`10.0`) through `0x4FFF` (`31.984375`) (`3,584` outputs), where M4 Max returns `x_bits + 1` (`+1` ULP) before snapping back to `x` at `0x5000` (`32.0`); fused `softplus[mac]` still matches standalone `softplus` on `65,536 / 65,536` inputs.

### 2.3 Exact Mathematical Specification of M2+ MAC Accumulation

Implemented verbatim in historical `round_f64_to_f16_ties_away` and `m2_ane_dot_exact` (`python/ane_weights/ane_oracle.py`; `ANE_M2_TICK_SCALE = 65536.0`, `ANE_M2_LIMIT_TICKS = 1 << 31`, `ANE_M2_ACC_LIMIT = 32768.0` in [`types.py`](../python/ane_weights/types.py)):

1. **Product quantization onto $2^{-16}$ ticks:** Given FP16 inputs $a_k, w_k$ with unbiased exponents $E_a, E_b \ge -14$:

$$
p_{\text{ticks}}(a_k, w_k) = \begin{cases} 0 & \text{if } E_a + E_b < -16 \text{ or } a_k w_k = 0 \\ \operatorname{sign}(a_k w_k)\,\left\lfloor \lvert a_k w_k \rvert \cdot 2^{16} + \tfrac{1}{2} \right\rfloor & \text{otherwise} \end{cases}
$$

2. **Preloaded bias:**

$$
b_{\text{ticks}} = \operatorname{sign}(b)\,\left\lfloor \lvert b \rvert \cdot 2^{16} + \tfrac{1}{2} \right\rfloor
$$

3. **Ordered running accumulation with sticky latch:** For channel index $k = 0, \dots, K - 1$:

$$
S_{-1} = b_{\text{ticks}}, \qquad S_k = S_{k-1} + p_{\text{ticks}}(a_k, w_k)
$$

   If at **any** step $k \in \{-1, 0, \dots, K-1\}$ we hit $\lvert S_k \rvert \ge 2^{31}$ ($\lvert S_k \rvert \cdot 2^{-16} \ge 32{,}768.0$), the accumulator locks to $\operatorname{sign}(S_k)\cdot\infty$ regardless of any subsequent terms that would cancel back toward zero.

4. **Output conversion & Q8 post-scale:** If not overflowed, $S_{K-1} \cdot 2^{-16}$ is rounded to FP16 with ties away from zero. For INT8 quantized weights (`w_k = q_k \cdot s_c`), Stage 2 accumulates $q_k \cdot a_k$ **first**, rounds the integer-scaled accumulator to FP16, and only **then** multiplies by $s_c$ in Stage 4 (rounding ties away from zero).

> **M4 Max (`H16G`) K-Tiling & Exact INT8 MAC Ceiling (`|q @ x| = 2,096,128`):** Live probes on M4 Max confirm both the `±32,768` FP16 sticky overflow and pre-scale Q8 accumulation (`K=1024, s=0.01, x=100` overflows while `s=1.0, x=1.0` returns `0.0000`; see §3.3). On M4 Max, direct `Q8` `constexpr_blockwise_shift_scale` sweeps pin the exact integer-accumulated MAC ceiling at **`|q @ x| = 2,096,128 = 65,504 × 32`** (matching `32×` internal K-tile / parallel partial-reduction headroom over `FP16_MAX = 65,504`, which also explains why intermediate `K=1024, s=0.01, x=1` and `x=10` probes with `|q*x| = 51,200` and `512,000` returned `0.0000` while `|q*x| = 5,120,000 > 2,096,128` overflowed). `ane-dictate` continues to enforce the stricter sequential M2 bound (`±32,768` and `fp8_scale < 150` on Q8 ops) as a conservative cross-generation safety guarantee across M2–M5.

---

## 3. The Four Silicon Cliffs Verified on M4 Max & How `ane-dictate` Solves Them

Running stock Parakeet TDT 0.6B v3 FP16 / INT8 weights straight onto ANE triggers four severe, hardware-specific failure modes. All four have been reproduced on M4 Max hardware and audited across `12` LibriSpeech utterances (`ls_00`–`ls_11`, `1,639` encoder frames) plus `0 dBFS` speech and `0 dBFS` impulse/spike stress tests.

### 3.1 Cliff 1 — Sticky `±32,768` (`2^15`) Running-Sum Overflow

Because the 32-bit signed fixed-point accumulator saturates at $2^{31} \times 2^{-16} = 32{,}768.0$ (half of FP16 max `65,504.0`), canceling sums overflow permanently if any prefix crosses `32,768`:
* M4 Max `conv1x1` canceling probe summing `+40,960` then `-40,960`: returns **`inf`**; `+20,480` then `-20,480`: returns **`0.0000`**.

### 3.2 Cliff 2 — `layer_norm` Internal `sum(x^2)` Cliff (`RMS >= 5.66` at `C = 1024`)

Standard MIL / CoreML `layer_norm` decomposes variance across channel dimension `C = 1024` using `reduce_sum(x * x)`:

$$
\sum_{c=0}^{C-1} x_c^2 \ge 32{,}768 \iff \operatorname{RMS}(x) \ge \sqrt{\frac{32{,}768}{1024}} = \sqrt{32} \approx 5.657 \quad \text{or} \quad \max_c \lvert x_c \rvert \ge \sqrt{32{,}768} \approx 181.02
$$

Because Conformer residual streams regularly carry channel activations from `100` up to nearly `9,000`, `sum(x^2)` explodes past `32,768` inside virtually every LayerNorm in the encoder:

* **Unscaled LibriSpeech audit (`ls_00..ls_11`, `1,639` frames):** Raw `sum(x^2)` peaked at **`481,232,294.3` (`4.81e8`)** with `max|x| = 8,864.0`, producing **`196,680` sticky-`Inf` LayerNorm failures** (`100%` of raw LayerNorm evaluations across all 24 layers).
* **Unscaled `0 dBFS` clipped speech / impulse stress clip:** Raw `sum(x^2)` peaked at **`879,796,015.4` (`8.80e8`)**, producing **`11,040` sticky-`Inf` events**.

#### Solution: Scale-Invariant `0.25`-Peak Guarded LayerNorm

Implemented in historical `MilFunc::layer_norm` (`src/ane/mil_ir.cpp`) and `layer_norm` (`export/parakeet_coreml.py`):

$$
\text{scale} = \max\Big(0.25 \cdot \max_c \lvert x_c \rvert,\; \operatorname{fp16}(1.0)\Big), \qquad x_{\text{safe}} = \frac{x}{\text{scale}}, \qquad \varepsilon = \operatorname{fp16}(6.10352 \times 10^{-5}) = 2^{-14}
$$

* **Mathematical guarantee:** Whenever $\max_c \lvert x_c \rvert > 4.0$, dividing by `0.25 * max(|x|)` guarantees $\lvert x_{\text{safe},c} \rvert \le 4.0$ everywhere, which strictly bounds the squared sum:

$$
\sum_{c=0}^{1023} x_{\text{safe},c}^2 \le 1024 \times 4.0^2 = 16{,}384 < 32{,}768
$$

* **Quiet-signal invariance:** Clamping `scale` below at `fp16(1.0)` prevents inflating sub-unit activations (`max(|x|) < 4`) by `1 / scale`, which would otherwise shrink variance relative to the fixed FP16 floor `epsilon = 2^-14` (`6.10352e-5`) and distort silent/low-amplitude frames. Because LayerNorm is mathematically invariant to positive uniform input scaling when variance dominates `epsilon`, output matches true FP32 LayerNorm cleanly.
* **Measured post-fix result:** Maximum internal `sum(x_safe^2)` drops from `4.81e8` to **`1,601.2`** on LibriSpeech (`ls_00..ls_11`) and from `8.80e8` to **`1,505.6`** on `0 dBFS` clipped impulse — **`0` sticky-`Inf` events**.

### 3.3 Cliff 3 — Q8 `constexpr_blockwise_shift_scale` Accumulates `q * x` *Before* `* s`

When weights are INT8-quantized (`w_c = q_c * s_c`, $q_c \in [-127, +127]$), the ANE hardware unpacks `q_c` directly into the MAC multiplier and accumulates **integer-scaled products `q_k * x_k` inside Stage 2**, deferring the per-channel scale multiplication `* s_c` to the Stage 4 epilogue:

$$
\text{Running sum in Stage 2} = \sum_{k} q_k x_k \approx \frac{1}{s_c} \sum_{k} w_k x_k
$$

Whenever a channel has a tiny scale factor $s_c \ll 1$ (for instance $s_c = 0.01$ or $0.001$), the integer product `q_k * x_k` is magnified by `1 / s_c` (`100×` to `1000×`) inside the `32,768` fixed-point accumulator **before** `* s_c` scales it back down.

**Direct M4 Max (`H16G`) Q8 silicon probe (`K = 1024`):**

| Probe Configuration (`K = 1024`) | Scaled `w * x` Magnitude | Unscaled `q * x` Magnitude | M4 Max Measured Output |
| :--- | :--- | :--- | :--- |
| `s = 0.01`, `x = 100` | `±51,200` (net `0`) | **`±5,120,000`** (`>> 32,768`) | **`inf`** (Cliff hit) |
| `s = 1.0`, `x = 1.0` | `±51,200` (net `0`) | `±51,200` | **`0.0000`** |

Because both probes produce identical scaled products `w * x` yet only `s = 0.01, x = 100` (`|q @ x| = 5,120,000 > 2,096,128`) overflows to `inf`, this directly confirms that Stage 2 accumulates `q * x` before applying `* s` in Stage 4, up to the measured M4 Max INT8 MAC ceiling **`|q @ x| = 2,096,128 = 65,504 × 32`**.

**Parakeet TDT 0.6B v3 M2 Oracle Q8 Audit Results:**
* **Uniform all-Q8 encoder:** **`L0.att_out`** reached `max |sum(q * x)| = 42,732.3 >= 32,768`, triggering **`11` sticky-`Inf` elements** on `0 dBFS` spike stress tests (`stress_0dbfs_spike_silence`). Meanwhile `L2.pw2` reached **`30,654.1`** and `L1.pw2` reached **`20,843.1`**.

#### Cliff 3b — Q8 `|x_j| >= 4096.0` (`2^12`) Input Pre-Scale Cliff, Exact `K = 16` SwiGLU Gauge & Exact FP16 RoPE

Independent of both the sequential `±32,768` accumulator bound and the M4 Max `|q @ x| = 2,096,128 = 65,504 × 32` INT8 MAC ceiling above, ANE's INT8 per-channel conv datapath (`constexpr_blockwise_shift_scale`) applies a **`2^4 = 16×` FP16 input pre-scale** before the MAC:

$$
4{,}094 \times 16 = 65{,}504 = \operatorname{FP16\_MAX}, \qquad 4{,}096 \times 16 = 65{,}536 \longrightarrow \operatorname{FP16}\ \pm\infty
$$

Consequently, **any single activation element with $\lvert x_j \rvert \ge 4{,}096.0$ ($2^{12}$)** overflows to `±Inf` inside the Q8 input path and poisons **every** output channel with `q[i, j] != 0` — even when `fp8_scales` underestimates real speech spikes or the dot-product sum would otherwise fit in `FP16`. On Cohere Transcribe 2.0B (`coreml_q8`), only the quadratic SwiGLU intermediates `silu(g) * u` entering `ff1_down` / `ff2_down` cross `4,096` (peaking at `6,197.5`), triggering `Inf` on `267 / 598` (`44.6%`) clips in `s1` (and `16` chunks in `s0`).

* **Exact `K = 16` SwiGLU Gauge (`SWIGLU_DOWN_GAUGE = 16.0` in [`spec.py`](../python/ane_weights/cohere/spec.py), [`cohere_coreml.py`](../export/cohere_coreml.py)):** Pre-scale `u` by `1 / 16 = 0.0625 = 2^-4` **before** multiplying by `silu(g)` and absorb `× 16` into `down_proj.weight` (leaving `down_proj.bias` unchanged):

$$
\text{mid} = \operatorname{SiLU}(g) \cdot \left(u \cdot 2^{-4}\right), \qquad W'_{\text{down}} = W_{\text{down}} \cdot \text{ff\_res\_scale} \cdot 16, \qquad b'_{\text{down}} = b_{\text{down}} \cdot \text{ff\_res\_scale}
$$

* **Zero mantissa rounding & headroom:** Multiplying by `2^-4` / `2^+4` shifts only the IEEE-754 binary16 exponent with zero rounding error, keeps `|mid| <= 4,094` up to `|silu(g) * u| <= 65,504` (`FP16_MAX`), prevents intermediate `silu(g) * u` FP16 overflow up to `1,048,064`, and keeps scaled weights well within FP16 normal range (`max|W'| ~ 13.4` on 2.0B `ff_res_scale = 1.0`). GPTQ-W4 calibration (`run_sequential_cohere_gptq_w4`) applies the identical `K = 16` gauge so calibration and MIL export stay bit-identical.
* **Exact FP16 RoPE table hygiene (`compress_cohere_encoder` in [`cohere_coreml.py`](../export/cohere_coreml.py)):** Using `OptimizationConfig(global_config=...)` with `weight_threshold = 2048` silently INT8-quantizes `cos_tbl`/`sin_tbl` RoPE lookup constants (`[1, 1, 80, 112] = 8,960 > 2,048` elements) into `constexpr_blockwise_shift_scale` ops (`mul_*_y_0`). `v2` export sets `global_config=None` with an explicit allowlist over the `8 × N` encoder linear conv ops (`l{i}_{suffix}`), keeping RoPE tables, depthwise convs (`l{i}_dw`), and RMSNorm gammas as untouched exact FP16 `const` tensors (enforced fail-closed by `audit_compressed_encoder_mil` and `ane-weights cohere-pipeline verify`).
* **M4 Max (`CPU_AND_NE`) hardware proof (`v2`):**
  * **Controlled unit probe ([`test_ane_q8_swiglu_gauge.py`](../tests/python/test_ane_q8_swiglu_gauge.py)):** On production `ff*_down` geometry (`3840 -> 1280, T = 112`, `100%` ANE), ungauged `K = 1.0` poisons all `1,280 / 1,280` output channels to `Inf` at both `silu(64) * 96.8125 = 6,196` and `silu(250) * 260 = 65,000`, whereas `K = 16.0` yields **`0` Inf / `0` NaN** and `cos > 0.9999` (`> 0.99999` at `65,000`) against `CPU_ONLY`.
  * **Full 48L `2.0B` `q8_v2` & `q4_v2` stress verification:** Across all `5` stress clips (`4` German FLEURS clips + `nonspeech_disturbances__breaths_rumble_dc`, `9` chunks × `3` stages = `27` ANE stage dispatches per bundle; `10` stress clip evaluations across `q8_v2` and `q4_v2`), both bundles record **`0` Inf / `0` NaN** across `s0`/`s1`/`s2` (`q8_v2` stage medians `12.75 / 12.61 / 12.68 ms` = `38.03 ms` sum; `q4_v2` `12.89 / 12.81 / 12.80 ms` = `38.50 ms` sum).

#### Solution: Selective FP16 Promotion by Layer Hazard & Outlier Relative-L2 Error

Both historical `MilBlob::add_linear` (`src/ane/mil_blob.cpp`) and `compress_model` (`export/parakeet_coreml.py`) promote high-risk and heavy-tail matrices to dense FP16:

1. **Mandatory FP16 promotion (`quantize=false` in `MilBlob::add_linear`, `mil_blob.cpp`):** `L0.att_out`, `L0.pw2`, `L1.pw2`, and `L2.pw2`.
2. **Row-wise relative-L2 outlier guard (`Q8_OUTLIER_REL_L2 = 0.04`):** Any linear/pointwise matrix whose worst output-row INT8 quantization error $\max_r \frac{\lVert W_r - \hat{W}_r \rVert_2}{\lVert W_r \rVert_2 + \epsilon} > 4\%$ stays in FP16 (`20` matrices on stock `model.safetensors`, dropping from `21` to `19` after Stage 1 algebraic gauges and Stage 5 Q8 row clipping in [`docs/weight-optimization.md`](weight-optimization.md)).
3. **CoreML `q4` safeguards (historical `export/parakeet_coreml.py`, [`policy.py`](../python/ane_weights/policy.py)):** Per-grouped-channel k-means `uint4` (`group_size = 32`) protects `L{0,1,2,22,23}`, `enc`, and all non-Macaron attention/conv projections under `--q4-policy hybrid` (vs. `L{0,22,23}`, `enc` under `legacy`), plus matrices with `q4_group_uni_rel > 2.0` (`Q4_OUTLIER_UNI_REL`, worst-row grouped uniform-step error relative to row RMS).
* **Measured post-fix result:** Across all remaining Q8 layers, the worst-case Stage 2 partial sum drops to **`11,925.9 << 32,768`** (`L23`), yielding **`0` sticky-`Inf` events** across all clips.

### 3.4 Cliff 4 — Hardware Activation LUT Drift + Folded-BatchNorm `dw_conv` Gain

1. **Inaccurate hardware activation LUTs (`docs/numerics.md`, historical `src/ane/mil_ir.cpp`):** Native ANE `sigmoid`, `gelu`, and `exp` execute via fixed coarse LUTs/piecewise approximations:
   * `gelu(0) = -0.000754` (non-zero offset at the origin)
   * `sigmoid(x)` flattens prematurely below `x = -9.93`
   * `exp(x)` overflows to `Inf` above `x = 11.09`
   * Native `sigmoid` / `SiLU` peak approximation error reaches **`~0.0146` – `0.015`**
2. **BatchNorm folding gain inside `9`-tap depthwise convs (`KERNEL = 9`):** Each Conformer convolution module folds BatchNorm (`gamma / sqrt(var + eps)`) into the preceding 9-tap `dw_conv` kernel `w'`, multiplying specific channels by massive gain factors:
   * **Layer 22, `ch = 1023`:** `660.30×` BN scale -> folded `L1(w') = 625.17`, worst-case Cauchy-Schwarz accumulator bound **`40,178.0 > 32,768`**.
   * **Layer 1, `ch = 421`:** `283.27×` BN scale -> folded `L1(w') = 903.47`, worst-case Cauchy-Schwarz accumulator bound **`51,322.8 > 32,768`**.
   * **Layer 2, `ch = 471`:** `93.46×` BN scale -> folded `L1(w') = 273.23`.
   * **Layer 0:** `3` hot channels exceeding `L1(w') > 128`, peaking at `L1(w') = 190.77`.

   Any `~0.015` LUT drift from the upstream GLU/SiLU activation immediately gets amplified up to `660×` by these folded depthwise kernels, while large signal spikes can push the `dw_conv` MAC accumulator itself above `32,768`.

#### Solution: Polynomial `tanh` Sigmoid/SiLU + `1/8` Algebraic `dw_conv` Scaling

* **Accurate `sigmoid` / `SiLU` (`accurate_sigmoid` / `accurate_silu`):** Bypass the native hardware sigmoid/SiLU LUT by computing $\sigma(x)$ via hyperbolic tangent:

$$
\sigma_{\text{acc}}(x) = 0.5 \cdot \tanh(0.5 \cdot x) + 0.5, \qquad \operatorname{SiLU}_{\text{acc}}(x) = x \cdot \sigma_{\text{acc}}(x)
$$

* **Algebraic `1/8` `dw_conv` channel pre-scaling (`L.dw_scale`):** For any depthwise channel `c` whose BatchNorm-folded kernel has $\lVert w'_c \rVert_1 > 128.0$, multiply both `w'_c` and `b'_c` by **`0.125` (`1/8`)** at export/load time, then immediately restore the channel output via a post-conv elementwise `mul` by **`8.0`**:

$$
y_c = \big(\operatorname{dw\_conv}(x_c,\; 0.125\,w'_c,\; 0.125\,b'_c)\big) \times 8.0
$$

* **Measured post-fix result:** Worst-case `dw_conv` Cauchy-Schwarz accumulator bound drops by `8×` from `51,322.8` to **`6,415.4 << 32,768`**, with a maximum observed running sum of **`620.32`** across all audited utterances and stress clips.

---

## 4. `MILBlob v2` Weight Encodings & `_ANECompiler` Legalization Rules

### 4.1 `MILBlob v2` Binary Container Layout

Raw MIL graphs store weight payloads in `weights/weight.bin` using the `MILBlob v2` container format (historical `src/ane/mil_blob.cpp` and `ane-native`):

* **File header (`64 bytes`):** `uint32_t count`, `uint32_t version = 2`, zero-padded to 64 bytes.
* **Per-tensor entry (`64-byte aligned` metadata descriptor + payload):**
  * `64-byte` `blob_metadata`: `uint32_t sentinel = 0xdeadbeef`, `uint32_t dtype`, `uint64_t payload_bytes`, `uint64_t data_start = meta_offset + 64`, plus `padding_bits` metadata; payload starts immediately at `data_start`.
* **`ane-native` validation & `aned` 4 GiB limit:** `ane-native` validates blob dtype IDs `1..17` and enforces total blob weight size `<= UINT32_MAX` (`< 4 GiB`) because `aned`'s `verifyBundleAtPath` suffers from a 32-bit length overflow above `4 GiB`.

### 4.2 Verified M4 Max `_ANECompiler` Weight Encoding Rules

Live `_ANECompiler` probes on M4 Max established exact accept/reject boundaries across weight dtypes:

| Blob `dtype` | Format & Bit Order | MIL Constructor & Parameter Shape | M4 Max `_ANECompiler` Status & Hardware Verification |
| :--- | :--- | :--- | :--- |
| **`dtype = 1`** | Dense IEEE 754 `fp16` | `const()` (`BLOBFILE`) | **Accepted natively.** |
| **`dtype = 4`** | Per-channel symmetric `int8` | `constexpr_blockwise_shift_scale` with `scale` shape `[out_c, 1, 1, 1]` | **Accepted natively.** Quantizes/accumulates `q * x` before `* s` (§3.3). |
| **`dtype = 4` (sub-ch)** | Blockwise sub-channel `int8` | `constexpr_blockwise_shift_scale` with `scale` shape `[out_c, in_c / 64, 1, 1]` on `conv` | **Rejected (`InvalidMILProgram`).** `_ANECompiler` rejects non-channel-wise sub-channel scales on ANE conv ops. |
| **`dtype = 11`** | **Low-nibble-first** `uint4` (`bits[3:0]` = even index, `bits[7:4]` = odd index) | `constexpr_lut_to_dense(indices=..., lut=...)` with **rank `K + 2 = 6`** FP16 LUT `[groups, 1, 1, 1, 16, 1]` or `[1, 1, 1, 1, 16, 1]` | **Accepted natively.** M4 silicon probe returned `y[0] = 16.8750` (matching low-nibble-first packing vs. `16.75` for high-nibble-first). |
| `dtype = 3` / malformed LUT | `uint8` LUT indices, bracket-only attrs (`constexpr_lut_to_dense()[...]`), or 1D/4D/5D LUT tensors | Any non-6D LUT tensor shape or `uint8` index blob on conv LUT | **Rejected (`InvalidMILProgram`).** Requires `uint4` (`dtype = 11`) indices and rank-6 `[groups, 1, 1, 1, 16, 1]` LUT. |

### 4.3 Graph Layout & Planner Legalization Rules

To achieve **100% ANE placement** (`2,126 / 2,126` ops in the weight-shared 3-bucket `parakeet-coreml:q4` bundle with `tanh`-based activations and all LayerNorms peak-guarded in `MLComputePlan` — historical `export/parakeet_coreml.py`) without CPU fallback islands:

* **Channel-major 4D `[1, C, 1, T]` layout:** Express linear projections as `1×1` `conv` over `[1, C, 1, T]` rather than trailing-axis `linear` / `matmul` operations, keeping the `C` axis aligned with the ANE compute core channel dimension and eliminating inter-layer transposes.
* **Zero-transpose `[1, H, D, T]` RelPos MHA:** Both query/key/value projections (`[1, 8, 128, T]`) and constant-folded relative-position projections (`linear_pos` pre-folded into `[1, 8, 128, 2T-1]`) operate in `[1, H, D, T]` layout so multi-head attention runs end-to-end without shape permutations around every `matmul`.
* **Tensor rank & extent bounds:** Activation tensors stay `<= 5D` (6D is accepted specifically for the `constexpr_lut_to_dense` LUT constant), single-axis extent stays `<= 16,384` (M1 hardware limit), and the 9-tap `dw_conv` (`KERNEL = 9`) sits well within the `<= 13` hardware convolution kernel width limit with 100% ANE residency in `MLComputePlan`.
* **Banned ANE ops (must remain outside encoder graph):** `LSTM` / `GRU`, `scatter`, `mod`, `one_hot`, `non_zero`, and bitwise/logical `and` / `or` / `xor` trigger CPU graph splits or compile failures and are kept in the CPU/NEON decoder stage (`int8_gemv.cpp`).

---

## 5. Runtime Dispatch (`parakeet-coreml` vs. `parakeet-ane`), QoS & iOS Sandbox

### 5.1 CoreML Public Runtime vs. Private `_ANEClient`

Historically, `ane-dictate` benchmarked both a public App-Store-legal CoreML backend (`src/asr/parakeet/parakeet_coreml.mm`, later superseded by [`cohere_coreml.mm`](../src/asr/cohere/cohere_coreml.mm)) and a direct private-framework `_ANEClient` backend (`src/asr/parakeet/parakeet_ane.cpp`) sharing identical MIL numerics safeguards:

| Metric / Property | `parakeet-coreml` (`q4` default, 3-bucket) | `parakeet-ane` (`_ANEClient` / `_ANEInMemoryModel`) |
| :--- | :--- | :--- |
| **Framework & API** | Public `CoreML.framework` (`MLComputeUnitsCPUAndNeuralEngine`) | Private `AppleNeuralEngine.framework` (`_ANEClient`) |
| **`MLComputePlan` ANE Placement** | **`2,126 / 2,126`** (`100%` ANE) | Native MIL compiled directly to ANE |
| **Warm Load Latency** | **`87–114 ms`** warm on M4 Max (cold CoreML compile cached on disk) | **`~12.1–12.3 s`** per process start (no persistent cross-process cache for in-memory MIL) |
| **End-to-End Batch Latency (M4 Max)** | **`16.6–18.2 ms`** (`5.6 s` `short_en`), **`52.1 ms`** (`17.9 s` `long_en`) | **`16.5 ms`** (`5.6 s` `short_en`), **`57.1 ms`** (`17.9 s` `long_en`) |
| **Host Process Peak Footprint** | **`164–174 MB`** (`aned` maps constant weights outside caller RSS) | **`1.42 GB`** (in-memory MIL + weight staging in caller address space) |
| **Concurrency / Multi-Process Lock** | Managed transparently by `aned` | `.ane-native.lock` (`O_EXLOCK \| O_NONBLOCK`) per program hash under `_CS_DARWIN_USER_TEMP_DIR` |
| **App Store & iOS Status** | **App-Store-legal**; works on macOS and iOS host apps via `src/ffi/dictate_ffi.h` | **Blocked** by App Store Guideline 2.5.1 (private APIs) & missing iOS `aned` sandbox entitlements |

### 5.2 iOS / iPadOS Memory Limits & Extension Architecture

Although CoreML `q4` keeps host-app inference memory low via `aned` weight sharing (`164.4 MB` steady inference footprint on iPhone 14 Pro Max `A16` for `parakeet-coreml:q4`, `0` Jetsam crashes for `cohere-coreml` `2.0B q4` with sequential cold-compile stage release), iOS **Keyboard Extensions** are subject to a strict `~60–80 MB` Jetsam termination ceiling. CoreML model loading and ANE inference therefore **must run inside the iOS host application**, with the keyboard extension communicating over App Group IPC rather than loading the encoder inside the extension process. For shared-weight MultiFunction `encoder_s{0,1,2}.mlmodelc` (`t32 + t112`), iOS gates secondary `t32` loading behind `e5rt::should_enable_ios_small_bucket` (`is_multifunction && os_proc_available_memory() >= 512 MiB`, falling back to `t112`-only on low-RAM extensions or legacy separate-weight `_t32.mlmodelc` bundles), while persisting `dev.anedictate.e5vault` inside the configured App Group container (`AneDictateAppGroup`).

### 5.3 ANE Sharing Etiquette & QoS Scheduling

Because ANE firmware arbitrates requests across system-wide clients using 8 hardware priority queues and aggressively power-gates the engine after idle periods (`~260 ms` wake penalty after `> 5 s` idle):

* **Zero-duty silence gating ([`audio_io.cpp`](../src/core/audio_io.cpp), [`audio_constants.hpp`](../src/core/audio_constants.hpp)):** Incoming 16 kHz audio passes through a speech-band RMS VAD (`is_silent`: 3 active 20 ms frames within 70 ms at `0.0010` AC RMS, **`-60 dBFS`**, above a `~90 Hz` first-difference crossover that rejects mains hum). Silent intervals and mic pauses trigger **`0%` ANE duty cycle**, avoiding needless background wakes and thermal throttling while sharing the engine cleanly with media/system workloads.
* **Session-scoped Latency-Critical QoS ([`hud.mm`](../src/platform/hud.mm)):** Active dictation windows hold a process activity assertion scoped strictly to the recording session using `NSActivityUserInitiatedAllowingIdleSystemSleep | NSActivityLatencyCritical` so ANE/P-core scheduling avoids efficiency-core throttling without blocking system sleep once dictation stops.

---

## 6. Reproducing Audits Locally & References

### 6.1 Unit & Real-ANE Hardware Regression Tests

Runs deterministic verification of `SWIGLU_DOWN_GAUGE = 16.0` (including the real M4 ANE `CPU_AND_NE` `|x_j| >= 4,096` overflow & `K = 16` fix test), exact FP16 RoPE hygiene, explicit unprofiled `fp8_scales` tracking, MIL/MILBlob v2 auditing, and the gated Cohere export pipeline:

```sh
uv run pytest \
  tests/python/test_ane_q8_swiglu_gauge.py \
  tests/python/test_cohere_q8_hygiene.py \
  tests/python/test_cohere_pipeline.py \
  tests/python/test_stats_eval_mil_eternal_laws.py
```

*(Historical Parakeet-only M2 oracle & `audit-ane` modules were pruned when Cohere Transcribe 2.0 became the sole Tier-1 engine.)*

### 6.2 Cohere Transcribe 2.0 CoreML ANE Audit & Verification (`ane-weights cohere-pipeline`)

Audits a stock checkpoint against all ANE hardware laws (`SWIGLU_DOWN_GAUGE = 16.0`, `PW2_DOWN_GAUGE = 4.0`, `fp8 < 150` Q8 MAC law, `res_scale = 2.0`, control-token vitality, explicit unprofiled `pw2` tracking) or directly audits an exported `.mlmodelc` bundle from `model.mil` + `weights/weight.bin`:

```sh
# Fast dry-run audit on a stock Cohere checkpoint (1–6 s, no CoreML compile):
uv run ane-weights cohere-pipeline --model <path/to/cohere-stock-dir> --dry-run

# Direct MIL + MILBlob v2 + SHA-256 verification of an exported unified Q4 bundle:
uv run ane-weights cohere-pipeline verify --bundle <path/to/coreml_q4>
```

### 6.3 CoreML ANE Bundle Export & `MLComputePlan` Inspection

For **Cohere Transcribe 2.0** (`2.0B`, `48L`, `3 × 16L` stages, unified `coreml_q4` bundle across macOS and iOS), internal op-level `Q8_CHANNEL` INT8 linear quantization (`34` protected ops inside `coreml_q4`) enforces three distinct hardware laws: the `|x_j| < 4,096.0` (`2^12`, `16×` input pre-scale — §3.3 Cliff 3b) per-element cliff, the `×127` pre-scale inside the ANE MAC accumulator (`±32,768` sequential M2 bound; `|q @ x| = 2,096,128 = 65,504 × 32` measured M4 Max INT8 ceiling; `fp8_scale < 150` law, peaking at `22,644` on `2.0B L45.ff1.down`), and exact FP16 RoPE constant preservation (`global_config=None`), whereas FP16-centroid `W4_LUT` and dense `FP16` avoid the INT8 cliffs. [`ane-weights cohere-pipeline`](../python/ane_weights/cohere/pipeline.py) and [`export/cohere_coreml.py`](../export/cohere_coreml.py) enforce `SWIGLU_DOWN_GAUGE = 16.0` on SwiGLU `down_proj`, `PW2_DOWN_GAUGE = 4.0` on unprofiled Conformer `pw2`, exact FP16 RoPE tables, 3-tier `FP16`/`Q8_CHANNEL`/`W4_LUT` placement, and `res_scale = 2.0` + peak-guarded `RMSNorm` on `48L` `2.0B` (`5,583 / 5,583` `100%` ANE ops in `MLComputePlan`; see [`docs/cohere-transcribe-architecture.md`](cohere-transcribe-architecture.md)).

```sh
uv run --python 3.12 --script export/cohere_coreml.py \
  --model <path/to/cohere-stock-dir> \
  --precision q4 --buckets 112 --out <path/to/out/coreml_q4>
```

*(Note: on macOS and iOS, shared-weight MultiFunction `encoder_s{0,1,2}.mlmodelc` (`--buckets 32,112 --multifunction`, exposing `t32` and `t112` over one weight blob) and legacy fixed-shape `T = 112` `encoder_s{0,1,2}_t112.mlmodelc` stages avoid runtime shape-switch recompiles and stay inside iPhone `A16` Jetsam cold-compile limits; iOS gates `t32` loading via `e5rt::should_enable_ios_small_bucket` at `is_multifunction && os_proc_available_memory() >= 512 MiB`, falling back to `t112`-only on low-RAM extensions. Legacy `export/parakeet_coreml.py` was retired in favor of `export/cohere_coreml.py`.)*

### 6.4 Upstream Pin

Historically pinned [`paoloanzn/ane-native`](https://github.com/paoloanzn/ane-native) at commit `68e7e97` with `patches/ane-native-v0.2.0.patch` (all MILBlob v2 record types + crashed stage cleanup, removed once the runtime moved exclusively to public CoreML); see inline links in §1–§6 and [`src/ffi/dictate_ffi.h`](../src/ffi/dictate_ffi.h) for active implementation files.
