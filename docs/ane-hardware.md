# Apple Neural Engine (ANE): Hardware Architecture, Numerics & Runtime Reference

This manual documents the execution model, fixed-point / FP16 MAC datapath, quantization encodings, numerical failure cliffs, and runtime trade-offs of the Apple Neural Engine (ANE), grounded strictly in:

1. **M1 (H13) RTL & System Architecture:** Spencer H. Bryngelson, [*Apple Neural Engine: Architecture, Programming, and Performance* (`arXiv:2606.22283`)](https://arxiv.org/abs/2606.22283).
2. **M2 (H14) Bit-Exact Silicon & FPGA Numerics:** José Ignacio Naranjo — [`123-code/Apple-Neural-Engine`](https://github.com/123-code/Apple-Neural-Engine) (`docs/numerics.md`, `oracle/m2_mac.py` — 296,323 FPGA/silicon-verified outputs including ~221k silicon vectors) and [*Rebuilding the M2 Neural Engine's Arithmetic on a $25 FPGA*](https://joseignacio.vercel.app/m2-neural-engine-fpga).
3. **M4 Max (H16G) Silicon Replay & `ane-dictate` Audits:** Bit-for-bit hardware replay of all **1,279,395** stored M2 vectors from `123-code/Apple-Neural-Engine` on `Apple M4 Max` (`h16g`, 16 ANE cores, macOS `27.2.1`, `aneforge 0.5.0`) plus full-encoder telemetry captured via [`python/ane_weights/ane_oracle.py`](../python/ane_weights/ane_oracle.py) and [`python/ane_weights/audit_ane.py`](../python/ane_weights/audit_ane.py) on Parakeet TDT 0.6B v3.

---

## 1. Hardware Execution Model & Memory Hierarchy

### 1.1 Software-to-Silicon Dispatch Stack

The ANE executes static, pre-compiled compute graphs packaged inside Mach-O task descriptor binaries (`0xbeefface` header magic, static control-flow task descriptors in `__TEXT,__text`):

```text
Application (CoreML / Private _ANEClient)
  └─ CoreML Cost Planner (regression-tree operator placement)
       └─ e5rt (Espresso v5 Runtime)
            └─ aned (System daemon: compiles MIL -> Mach-O, signs programs, maps weights)
                 └─ Kernel Driver (DART IOMMU page tables, command ring, doorbell MMIO)
                      └─ Embedded ARM RTOS Firmware (8 priority queues -> HW task descriptors)
                           └─ ANE Silicon (MAC Compute Cores + Planar Engine + Fixed Epilogue + SRAM + DMA)
```

* **`aned` isolation:** Only `aned` communicates directly with the ANE kernel driver (`H11ANE` / `H1xANE`). Under CoreML, `aned` caches compiled E5 artifacts on disk and maps constant weights in the daemon process rather than the caller's RSS.
* **Static control flow:** Task descriptors inside `__TEXT,__text` encode fixed tensor geometries, memory tiles, and tile dependencies. Dynamic shapes are unsupported natively; `ane-dictate` compiles discrete buckets `T ∈ {32, 112}` ([`common.hpp`](../src/asr/parakeet/common.hpp), [`parakeet_coreml.py`](../export/parakeet_coreml.py)).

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
* **Fused Encoder on ANE:** All `24` FastConformer encoder blocks (`9`-tap depthwise convolution, `KERNEL = 9` + RelPos MHA + twin SwiGLU FFNs + LayerNorms) plus the encoder projection **`joint.enc`** (`Linear(1024 -> 640)`) are fused into a **single monolithic ANE dispatch** per audio window (`T = 32` for short commands `<= 2.56 s`, `T = 112` for chunks `<= 8.8 s`). One dispatch pays the `~0.19 ms` overhead once instead of per-layer (`24 × ~0.19 ms` would add `~4.6 ms` of empty firmware overhead before touching a single MAC).
* **Autoregressive Decoder on P-Core L2 NEON (`int8_gemv.cpp`):** The 2-layer TDT LSTM predictor (`pred_dim = 640`), joint summation, and output vocabulary classifier (`joint_dim = 640`, `vocab = 8,192`) run step-by-step at `batch = 1`. CoreML cannot execute `LSTM` / `GRU` ops on ANE without inserting CPU graph splits (paying host synchronization + `~0.19 ms` ANE re-entry per token), and an `M = 1` autoregressive GEMV is DRAM/cache-latency bound rather than compute-bound. Instead, [`src/asr/int8_gemv.cpp`](../src/asr/int8_gemv.cpp) executes quantized `int8` GEMV with ARM NEON `vdotq_s32` (`SDOT`) across `1..6` P-core threads (`hw.perflevel0.physicalcpu`), keeping the decoder resident in P-core L2 cache with sub-millisecond per-step latency.

---

## 2. Exact MAC Datapath: M1 (H13 Paper) vs. Measured M2+ Silicon (H14+)

While Bryngelson (2026) documents M1 (`H13`) RTL behavior with a narrow floating/Radix-4 alignment accumulator, Naranjo's FPGA reverse-engineering and 296,323-output silicon verification on M2 (`H14`, matching our M4 Max `H16G` oracle probes) revealed a **completely redesigned fixed-point accumulator** starting on M2+.

### 2.1 Five-Stage Hardware MAC Datapath (M2+ Silicon Model)

```text
  [Stage 0: DMA Unpack]         [Stage 1: Product & Bias Grid]        [Stage 2: Fixed-Point Accumulator]
  ┌─────────────────────┐      ┌──────────────────────────────┐      ┌──────────────────────────────────┐
  │ Act a_k (fp16)      │      │ Exact p_k = a_k * w_k        │      │ 32-bit signed int (sign + 31b)   │
  │   (denormals kept,  │─────▶│   If E_a + E_b < -16: p_k=0  │─────▶│ LSB = 2^-16 (= 1/65536)          │
  │    E_a = max(e-15,  │      │   Else round(p_k) to 2^-16   │      │                                  │
  │          -14))      │      │     (ties away from zero)    │      │ Running prefix sum (in order):   │
  │                     │      │                              │      │   acc = bias_ticks + sum p_ticks │
  │ Weight w_k (fp16 /  │      │ Preloaded bias b (fp16):     │      │   CRITICAL CLIFF:                │
  │   int8 q_k / uint4  │      │   Rounded to 2^-16 grid      │      │   If |acc| >= 2^31 (32,768.0):   │
  │   LUT)              │      │   (ties away) & loaded BEFORE│      │     LATCH STICKY +/-Inf FOREVER! │
  └─────────────────────┘      │   products in channel order  │      └────────────────┬─────────────────┘
                               └──────────────────────────────┘                       │
                                                                                      ▼
  [Stage 4: Post-Scale & Activation Epilogue]                 [Stage 3: Output FP16 Conversion]
  ┌───────────────────────────────────────────────────┐      ┌──────────────────────────────────────────┐
  │ 1. Multiply by per-channel scale * s_c (for q8):  │◀─────│ Convert fixed-point acc * 2^-16 -> fp16  │
  │      Round(fp16_val * s_c) ties away from zero    │      │   (ties away from zero; denormals kept)  │
  │      NOTE: * s_c happens AFTER Stage 2 sum!       │      │   e.g. 2048 + 1 -> 2050, 2052 + 1 -> 2054│
  │ 2. ReLU or Hardware Activation LUT (planar/epi.)  │      │   Sticky overflow emits +/-Inf           │
  └───────────────────────────────────────────────────┘      └──────────────────────────────────────────┘
```

### 2.2 Side-by-Side Comparison: M1 (H13 Paper) vs. M2+ Silicon (H14+)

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

### 2.3 Cross-Generation Hardware Replay: Apple M4 Max (`h16g`) vs. M2 (`h14g`)

Replaying every stored input vector from [`123-code/Apple-Neural-Engine`](https://github.com/123-code/Apple-Neural-Engine) (`silicon/vectors/`) directly on **Apple M4 Max (`h16g`, 16 ANE cores, macOS `27.2.1`, `aneforge 0.5.0`, `opt=0`)** establishes directly that the M2 fixed-point MAC accumulator and epilogue rules hold unchanged on M4 Max:

| Vector Suite | Outputs Replayed | M4 Max vs. M2 Exact (`uint16`) | M4 Max vs. Oracle Exact | Max ULP Diff |
| :--- |---:|---:|---:|---:|
| Probes (`m2_probes`: cancellation, denorm, NaN, ties) | `54` | **`54 / 54`** | `54 / 54` | `0` |
| `K=1` products (`k1`, `small_w`, `denorm`) | `196,608` | **`196,608 / 196,608`** | `196,608 / 196,608` | `0` |
| Matmuls `K=2..16384` + summation order | `12,805` | **`12,805 / 12,805`** | `12,805 / 12,805` | `0` |
| Convolutions (`1x1`, `3x3 s1/s2`, `depthwise`) | `11,776` | **`11,776 / 11,776`** | `11,776 / 11,776` | `0` |
| Epilogue (`epi_bias*`, `epi_scale*`, `open_questions`) | `9,576` | **`9,576 / 9,576`** | `9,576 / 9,576` | `0` |
| **Subtotal — MAC, Matmul, Conv & Epilogue** | **`230,779`** | **`230,779 / 230,779` (100%)** | **`230,779 / 230,779`** | **`0`** |
| 7 Activation LUTs (`relu`, `sigmoid`, `tanh`, `exp`, `gelu`, `silu`, `erf`, standalone + fused) | `917,504` | **`917,504 / 917,504` (100%)** | `917,504 / 917,504` | `0` |
| `softplus` LUT (standalone + fused `65,536 × 2`) | `131,072` | `127,488 / 131,072` (`3,584` diff) | `127,488 / 131,072` | **`+1` ULP** |
| **Grand Total** | **`1,279,395`** | **`1,275,811 / 1,279,395` (`99.72%`)** | `1,275,811 / 1,279,395` | `1` |

* **What stayed identical (`h14g` == `h16g`):** All `230,779` MAC/bias/scale outputs—including `K=16384` random matmuls, denormal exponent `-14` retention, `Ea + Eb < -16` product drops, ties-away-from-zero rounding, signed `±NaN -> ±Inf`, and sticky `±32,768` overflow—plus **all `917,504` outputs** of `relu`, `sigmoid`, `tanh`, `exp`, `gelu`, `silu`, and `erf` match bit-for-bit (`0` mismatches, `100%` deterministic across repeats).
* **The one `h16g` difference (`softplus`):** Across the contiguous positive range **`0x4900` (`10.0`) through `0x4FFF` (`31.984375`)** inclusive (`1,792` inputs standalone + `1,792` fused = `3,584` outputs), M2 (`h14g`) returns the exact identity `x_bits`, whereas M4 Max (`h16g`) returns **`x_bits + 1` (`+1 ULP`)**, snapping back to `x` at `0x5000` (`32.0`). Fused `softplus` still matches standalone `softplus[mac]` on **65,536 / 65,536** inputs on M4 Max.

### 2.4 Exact Mathematical Specification of M2+ MAC Accumulation

Implemented verbatim in [`round_f64_to_f16_ties_away`](../python/ane_weights/ane_oracle.py) and [`m2_ane_dot_exact`](../python/ane_weights/ane_oracle.py) (`ANE_M2_TICK_SCALE = 65536.0`, `ANE_M2_LIMIT_TICKS = 1 << 31`, `ANE_M2_ACC_LIMIT = 32768.0` in [`types.py`](../python/ane_weights/types.py)):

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

> **M4 Max (`H16G`) K-Tiling Observation:** Live probes on M4 Max confirm both the `±32,768` FP16 sticky overflow and pre-scale Q8 accumulation (`K=1024, s=0.01, x=100` overflows while `s=1.0, x=1.0` returns `0.0000`; see §3.3). Notably, intermediate Q8 test points `K=1024, s=0.01, x=1` and `x=10` returned `0.0000` on M4 Max even though a strictly sequential single-lane running prefix sum would overflow at `|q*x| = 51,200` and `512,000`, indicating internal `K`-tiling or parallel partial reduction trees on M4+ silicon before the final sum. `ane-dictate` therefore audits against the stricter sequential M2 oracle bound (`32,768` sequential prefix sum) as a conservative safety guarantee across M2–M5.

---

## 3. The Four Silicon Cliffs Verified on M4 Max & How `ane-dictate` Solves Them

Running stock Parakeet TDT 0.6B v3 FP16 / INT8 weights straight onto ANE triggers four severe, hardware-specific failure modes. All four have been reproduced on M4 Max hardware and audited across `12` LibriSpeech utterances (`ls_00`–`ls_11`, `1,639` encoder frames) plus `0 dBFS` speech and `0 dBFS` impulse/spike stress tests.

### 3.1 Cliff 1 — Sticky `±32,768` (`2^15`) Running-Sum Overflow (Half of FP16 Max)

Because the 32-bit fixed-point accumulator encodes signed values with 1 sign bit + 31 magnitude bits at `2^-16` resolution:

$$
\text{Max finite accumulator magnitude} < 2^{31} \times 2^{-16} = 2^{15} = 32{,}768.0
$$

This is **half** of FP16's normal finite range (`65,504.0`). Crucially, because the overflow latch is sticky on the running prefix sum, a canceling pair whose final dot product is mathematically `0.0` still permanently outputs `±Inf` if its partial sum crosses `32,768`.

**Direct M4 Max (`H16G`) FP16 `conv1x1` probe verification:**
* Alternating positive/negative FP16 `conv` probes summing to `0`: partial sum reaching **`+40,960` then `-40,960`** returns **`inf`**.
* Matching canceling probe peaking at **`+20,480` then `-20,480`**: returns **`0.0000`**.

### 3.2 Cliff 2 — `layer_norm` Internal `sum(x^2)` Cliff (`RMS >= 5.66` at `C = 1024`)

Standard MIL / CoreML `layer_norm` decomposes variance across channel dimension `C = 1024` using `reduce_sum(x * x)`:

$$
\sum_{c=0}^{C-1} x_c^2 \ge 32{,}768 \iff \operatorname{RMS}(x) \ge \sqrt{\frac{32{,}768}{1024}} = \sqrt{32} \approx 5.657 \quad \text{or} \quad \max_c \lvert x_c \rvert \ge \sqrt{32{,}768} \approx 181.02
$$

Because Conformer residual streams regularly carry channel activations from `100` up to nearly `9,000`, `sum(x^2)` explodes past `32,768` inside virtually every LayerNorm in the encoder:

* **Unscaled LibriSpeech audit (`ls_00..ls_11`, `1,639` frames):** Raw `sum(x^2)` peaked at **`481,232,294.3` (`4.81e8`)** with `max|x| = 8,864.0`, producing **`196,680` sticky-`Inf` LayerNorm failures** (`100%` of raw LayerNorm evaluations across all 24 layers).
* **Unscaled `0 dBFS` clipped speech / impulse stress clip:** Raw `sum(x^2)` peaked at **`879,796,015.4` (`8.80e8`)**, producing **`11,040` sticky-`Inf` events**.

#### Solution: Scale-Invariant `0.25`-Peak Guarded LayerNorm

Implemented in `MilFunc::layer_norm` ([`parakeet_ane.cpp`](../src/asr/parakeet/parakeet_ane.cpp)) and `peak_guarded_ln` ([`parakeet_coreml.py`](../export/parakeet_coreml.py)):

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

Because both probes produce identical scaled products `w * x` yet only `s = 0.01, x = 100` overflows to `inf`, this directly confirms that Stage 2 accumulates `q * x` before applying `* s` in Stage 4.

**Parakeet TDT 0.6B v3 M2 Oracle Q8 Audit Results:**
* **Uniform all-Q8 encoder:** **`L0.att_out`** reached `max |sum(q * x)| = 42,732.3 >= 32,768`, triggering **`11` sticky-`Inf` elements** on `0 dBFS` spike stress tests (`stress_0dbfs_spike_silence`). Meanwhile `L2.pw2` reached **`30,654.1`** and `L1.pw2` reached **`20,843.1`**.

#### Solution: Selective FP16 Promotion by Layer Hazard & Outlier Relative-L2 Error

Both `load_ane` / `add_linear` ([`parakeet_ane.cpp`](../src/asr/parakeet/parakeet_ane.cpp)) and `compress_model` ([`parakeet_coreml.py`](../export/parakeet_coreml.py)) promote high-risk and heavy-tail matrices to dense FP16:

1. **Mandatory FP16 promotion (`force_fp16` in `parakeet_ane.cpp`):** `L0.att_out`, `L0.pw2`, `L1.pw2`, and `L2.pw2`.
2. **Row-wise relative-L2 outlier guard (`Q8_OUTLIER_REL_L2 = 0.04`):** Any linear/pointwise matrix whose worst output-row INT8 quantization error $\max_r \frac{\lVert W_r - \hat{W}_r \rVert_2}{\lVert W_r \rVert_2 + \epsilon} > 4\%$ stays in FP16. On Parakeet TDT 0.6B v3 (`model.safetensors`), this promotes exactly **20 matrices**:
   `L0.ff1_up`, `L0.ff1_down`, `L0.pw2`, `L0.ff2_up`, `L0.ff2_down`, `L1.ff1_down`, `L6.ff2_up`, `L8.ff2_up`, `L9.ff2_up`, `L11.pw2`, `L12.ff1_down`, `L13.ff1_down`, `L13.pw1`, `L15.ff1_down`, `L20.ff2_down`, `L21.ff1_down`, `L22.ff1_down`, `L22.ff2_up`, `L22.ff2_down`, `L23.ff1_down`.
3. **CoreML `q4` safeguards (`parakeet_coreml.py`):** Per-grouped-channel k-means `uint4` (`group_size = 32`) excludes sensitive edge/projection blocks (`l0_*`, `l22_*`, `l23_*`, `enc` kept in `q8`/`fp16`) and promotes heavy-tailed matrices with `Q4_OUTLIER_UNI_REL > 2.0` (`max(rel_l2 / uniform_rel_l2)`) to `q8`/`fp16`.
* **Measured post-fix result:** Across all remaining Q8 layers, the worst-case Stage 2 partial sum drops to **`11,925.9 << 32,768`** (`L23`), yielding **`0` sticky-`Inf` events** across all clips.

### 3.4 Cliff 4 — Hardware Activation LUT Drift + Folded-BatchNorm `dw_conv` Gain

1. **Inaccurate hardware activation LUTs (`docs/numerics.md`, `parakeet_ane.cpp`):** Native ANE `sigmoid`, `gelu`, and `exp` execute via fixed coarse LUTs/piecewise approximations:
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

Raw MIL graphs store weight payloads in `weights/weight.bin` using the `MILBlob v2` container format (implemented in [`parakeet_ane.cpp`](../src/asr/parakeet/parakeet_ane.cpp) and `ane_native`):

* **File header (`64 bytes`):** `uint32_t count`, `uint32_t version = 2`, zero-padded to 64 bytes.
* **Per-tensor entry (`64-byte aligned` metadata descriptor + payload):**
  * `64-byte` `blob_metadata`: `uint32_t sentinel = 0xdeadbeef`, `uint32_t dtype`, `uint64_t payload_bytes`, `uint64_t data_start = meta_offset + 64`, plus `padding_bits` metadata; payload starts immediately at `data_start`.
* **`ane-native` validation & `aned` 4 GiB limit:** `ane-native` validates blob dtype IDs `1..17` and enforces total blob weight size `< UINT32_MAX` (`4 GiB - 1 B`) because `aned`'s `verifyBundleAtPath` suffers from a 32-bit length overflow above `4 GiB`.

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

To achieve **100% ANE placement** (`1,729 / 1,729` ops with Stage 0 + Stage 1 (`algebraic_gauges_only`) + Stage 4 + Stage 5 (`ane_ste_distill` Stage 2 rolled back in Stage 3), `--fast-ane` `ln_guard=all`, or `2,093 / 2,093` standard `tanh` ops for `q8`/`q4` in `MLComputePlan` — [`parakeet_coreml.py`](../export/parakeet_coreml.py)) without CPU fallback islands:

* **Channel-major 4D `[1, C, 1, T]` layout:** Express linear projections as `1×1` `conv` over `[1, C, 1, T]` rather than trailing-axis `linear` / `matmul` operations, keeping the `C` axis aligned with the ANE compute core channel dimension and eliminating inter-layer transposes.
* **Zero-transpose `[1, H, D, T]` RelPos MHA:** Both query/key/value projections (`[1, 8, 128, T]`) and constant-folded relative-position projections (`linear_pos` pre-folded into `[1, 8, 128, 2T-1]`) operate in `[1, H, D, T]` layout so multi-head attention runs end-to-end without shape permutations around every `matmul`.
* **Tensor rank & extent bounds:** Activation tensors stay `<= 5D` (6D is accepted specifically for the `constexpr_lut_to_dense` LUT constant), single-axis extent stays `<= 16,384` (M1 hardware limit), and the 9-tap `dw_conv` (`KERNEL = 9`) sits well within the `<= 13` hardware convolution kernel width limit with 100% ANE residency in `MLComputePlan`.
* **Banned ANE ops (must remain outside encoder graph):** `LSTM` / `GRU`, `scatter`, `mod`, `one_hot`, `non_zero`, and bitwise/logical `and` / `or` / `xor` trigger CPU graph splits or compile failures and are kept in the CPU/NEON decoder stage (`int8_gemv.cpp`).

---

## 5. Runtime Dispatch (`parakeet-coreml` vs. `parakeet-ane`), QoS & iOS Sandbox

### 5.1 CoreML Public Runtime vs. Private `_ANEClient`

`ane-dictate` includes both a public App-Store-legal CoreML backend ([`parakeet_coreml.mm`](../src/asr/parakeet/parakeet_coreml.mm)) and a direct private-framework `_ANEClient` backend ([`parakeet_ane.cpp`](../src/asr/parakeet/parakeet_ane.cpp)) sharing identical MIL numerics safeguards:

| Metric / Property | `parakeet-coreml` (`q8` / `q4`) | `parakeet-ane` (`_ANEClient` / `_ANEInMemoryModel`) |
| :--- | :--- | :--- |
| **Framework & API** | Public `CoreML.framework` (`MLComputeUnitsCPUAndNeuralEngine`) | Private `AppleNeuralEngine.framework` (`_ANEClient`) |
| **`MLComputePlan` ANE Placement** | **`1,729 / 1,729`** (`--fast-ane` `ln_guard=all`) / **`2,093 / 2,093`** (`q8`, `q4`) | Native MIL compiled directly to ANE |
| **Warm Load Latency** | **`84–107 ms`** warm on M4 Max (`88–107 ms` `q8`, `84–102 ms` `q4`; cold CoreML compile cached on disk, `6.3 s` measured on `q4` recompile) | **`~12.1–12.3 s`** per process start (`12,089–12,301 ms` on M4 Max; no persistent cross-process cache for in-memory MIL) |
| **Encoder Forward (`q8`, M4 Max)** | **`12.50 ms`** (`5.63 s` clip; `15.60 ms` total), **`36.90 ms`** (`17.93 s` clip; `53.70 ms` total) | **`13.45 ms`** (`5.63 s` clip; `16.50 ms` total), **`40.45 ms`** (`17.93 s` clip; `57.10 ms` total) |
| **Host Process RSS** | **`141–145 MB`** RSS (`132–135 MB` peak on M4 Max; `q8`: `141–144 MB`, `q4`: `143–145 MB`; weights reside in `aned`) | **`~1.42 GB`** (`1,409–1,412 MB` peak / `1,418–1,420 MB` RSS; in-memory MIL + weight staging in caller address space) |
| **Concurrency / Multi-Process Lock** | Managed transparently by `aned` | `.ane-native.lock` (`O_EXLOCK \| O_NONBLOCK`) per program hash under `_CS_DARWIN_USER_TEMP_DIR` |
| **App Store & iOS Status** | **App-Store-legal**; works on macOS and iOS host apps | **Blocked** by App Store Guideline 2.5.1 (private APIs) & missing iOS `aned` sandbox entitlements |

### 5.2 iOS / iPadOS Memory Limits, Extension Architecture & Physical A16 Telemetry

Although CoreML `q4`/`q8` keeps host-app RSS around `141–145 MB` via `aned` weight sharing (`141–151 MB` measured peak on iPhone 14 Pro Max), iOS **Keyboard Extensions** are subject to a strict `~60–80 MB` Jetsam termination ceiling. CoreML model loading and ANE inference therefore **must run inside the iOS host application**, with the keyboard extension communicating over App Group IPC rather than loading the encoder inside the extension process. The proprietary App Store host app lives in `ane-dictate-ios`, which consumes this repository as a git submodule.

Measured on **iPhone 14 Pro Max (`A16 ANE`, `16` cores, `Q8` `1,729`-op Stage 0/1/4/5 bundle):**

| Benchmark Mode | Workload | Latency / Throughput | ANE Plan / Memory / Thermal |
| :--- | :--- | :--- | :--- |
| **Streaming E2E** (`--mode stream`) | `clean_sample_en` (`5.855 s`, `100 ms` ticks) | Enc `p50 16.8 ms` / `p95 17.6 ms`, `stop_ms / last_word_lag_ms 30.5 ms`, `RTFx 4.21` | `1,729/1,729` (`100%` ANE), `151 MB` peak RSS, `nominal -> nominal` |
| **Streaming Pause-Resume** (`--mode stream`) | `pause_resume_en` (`14.21 s`, `+2.5 s` silence) | Enc `p50 17.0 ms` / `p95 17.7 ms`, `32.0 ms` stop lag, `112/143` active ticks, `RTFx 4.91` | Clean pause-resume recovery (`0` silence wakes) |
| **Thermal Endurance** (`--mode endurance`, `30 s`) | `896` measured runs on `5.855 s` clip (`0` failures) | Wall `p50 33.8 ms` / `p95 35.7 ms` / `max 38.7 ms`, **`RTFx 174.83×`**, drift `1.053` | Warm reload `124.3 ms`, `141 MB` peak RSS, `nominal -> fair`, `WER 0.0%` |

### 5.3 ANE Sharing Etiquette & QoS Scheduling

Because ANE firmware arbitrates requests across system-wide clients using 8 hardware priority queues and aggressively power-gates the engine after idle periods (`~260 ms` wake penalty after `> 5 s` idle):

* **Zero-duty silence gating ([`stream.cpp`](../src/core/stream.cpp)):** Incoming 16 kHz audio passes through a speech-band RMS VAD (`is_silent`: 3 active 20 ms frames within 70 ms at `0.0010` AC RMS, **`-60 dBFS`**, above a `~90 Hz` first-difference crossover that rejects mains hum). Silent intervals and mic pauses trigger **`0%` ANE duty cycle**, avoiding needless background wakes and thermal throttling while sharing the engine cleanly with media/system workloads.
* **Session-scoped Latency-Critical QoS ([`hud.mm`](../src/platform/hud.mm)):** Active dictation windows hold a process activity assertion scoped strictly to the recording session using `NSActivityUserInitiatedAllowingIdleSystemSleep | NSActivityLatencyCritical` so ANE/P-core scheduling avoids efficiency-core throttling without blocking system sleep once dictation stops.

---

## 6. Reproducing Audits Locally & References

Unit tests and CLI entrypoints below were verified in this workspace via `uv run`:

### 6.1 Unit Tests for M2+ Bit-Exact Oracle & Silicon Cliffs

Runs deterministic verification of Rules 1–5 (cancellation, ties-away-from-zero rounding, sticky `32,768` latch, denormal exponent retention / `Ea + Eb < -16` drop, and the `K=1024, s=0.01, x=100` Q8 overflow probe):

```sh
uv run pytest tests/python/test_ane_oracle.py
```

### 6.2 Full-Model Numerics & Cliff Audit (`ane-weights audit-ane`)

Audits LayerNorm squared sums, Q8 partial sums, outlier promotions, activation LUT drift, and BatchNorm-folded `dw_conv` accumulator safety across speech and stress clips:

```sh
uv run ane-weights audit-ane \
  --model <path/to/parakeet-tdt-0.6b-v3> \
  --human-dir <path/to/librispeech-dir> \
  --per-layer-detail \
  --json ane_m2_numerics_audit.json
```

*(Supports `--model`, `--human-dir`, `--max-clips`, `--per-layer-detail`, and `--json`.)*

### 6.3 CoreML ANE Bundle Export & `MLComputePlan` Inspection

Exports one CoreML encoder (`q8` or `q4`) that takes `T ∈ {32, 112}` as enumerated shapes, runs `coremlcompiler`, and verifies `100%` ANE placement via `MLComputePlan`. An ML Program allows enumerated shapes on one input only, so the features and the two masks travel as the channels of a single `packed` input `[1, 1026, 1, T]`; the `T = 32` relative-position table is the middle of the `T = 112` one and is cut out by the input length. The backend loads the model once per length: one instance switched between lengths recompiles on every switch (`~35 ms` on M4 Max against a `13 ms` pass). On iOS it loads the large bucket alone (`CoreMLBuckets::large_only`), from `encoder_t112.mlmodelc` where the bundle has one: the first load of a model compiles it for the ANE, one model at a time (`~6.5 s` and `650 MB` in `ANECompilerService` per fixed-shape `q8` model on M4 Max), so the first start is `7.0 s` for `encoder_t112` alone against `12.5–13.5 s` for the pair or for the shared model, which is compiled for both lengths in any case; short windows then cost a `12 ms` pass instead of `6 ms`. `--buckets separate` writes the fixed-shape pair `encoder_t32` / `encoder_t112` instead.

```sh
uv run --python 3.12 --script export/parakeet_coreml.py \
  --model <path/to/parakeet-tdt-0.6b-v3> \
  --precision q8
```

*(Supports `--precision {q8,q4}`, `--q4-policy {legacy,hybrid}`, `--buckets {shared,separate}`, `--gptq`, `--calibrate-head`, `--fast-ane`, `--ln-guard {all,l0,none}`, `--out`, and `--no-compile`.)*

For **Cohere Transcribe 2.0** (`2.0B` `48L` `3 × 16L` stages and `2.0-nano` `24L`), `Q8` INT8 linear quantization (`×127` pre-scale inside the same `±32,768` ANE MAC accumulator) overflows high-activation layers (`fp8_scale >= 150`, peaking at `22,644` on `2.0B L45.ff1.down`), whereas FP16-centroid `W4_LUT` and dense `FP16` do not. [`ane-weights cohere-pipeline`](../python/ane_weights/cohere/pipeline.py) and [`export/cohere_coreml.py`](../export/cohere_coreml.py) enforce a 3-tier `FP16`/`Q8`/`W4_LUT` placement plus `res_scale = 2.0` + peak-guarded `RMSNorm` on `48L` `2.0B` (see [`docs/cohere-transcribe-architecture.md`](cohere-transcribe-architecture.md)).

### 6.4 Acknowledgments, References & Source Map

The hardware arithmetic model and fixed-point safeguard rules in this repository build directly on the foundational reverse-engineering work of:

* **José Ignacio Naranjo** — [*Rebuilding the M2 Neural Engine's Arithmetic on a $25 FPGA*](https://joseignacio.vercel.app/m2-neural-engine-fpga) and [`123-code/Apple-Neural-Engine`](https://github.com/123-code/Apple-Neural-Engine) (`docs/numerics.md`, `oracle/m2_mac.py`), which established the M2 `2^-16` fixed-point product grid, `32`-bit accumulator, sticky `±32,768` saturation latch, ties-away-from-zero rounding, and activation LUT characterizations.
* **Spencer H. Bryngelson** — [*Apple Neural Engine: Architecture, Programming, and Performance* (`arXiv:2606.22283`)](https://arxiv.org/abs/2606.22283), which documented the ANE compute/planar/DMA architecture, Mach-O `0xbeefface` dispatch stack, M1 Radix-4 datapath, SRAM footprint behavior, and CoreML cost-planner constraints.
* **Paolo Anzini** — [`paoloanzn/ane-native`](https://github.com/paoloanzn/ane-native), the upstream C++ `_ANEInMemoryModel` / `_ANEClient` wrapper pinned at `68e7e97` with [`patches/ane-native-v0.2.0.patch`](../patches/ane-native-v0.2.0.patch).
* **Repository Implementations:**
  * [`python/ane_weights/ane_oracle.py`](../python/ane_weights/ane_oracle.py) — M2+ fixed-point oracle & LayerNorm/Q8/`dw_conv` auditors
  * [`python/ane_weights/audit_ane.py`](../python/ane_weights/audit_ane.py) — End-to-end utterance & stress-clip ANE audit driver
  * [`tests/python/test_ane_oracle.py`](../tests/python/test_ane_oracle.py) — Bit-exact M2 oracle & Q8 cliff unit tests
  * [`export/parakeet_coreml.py`](../export/parakeet_coreml.py) — Guarded Parakeet CoreML (`q8` / `q4`) exporter & `MLComputePlan` verifier
  * [`export/cohere_coreml.py`](../export/cohere_coreml.py) & [`python/ane_weights/cohere/pipeline.py`](../python/ane_weights/cohere/pipeline.py) — Cohere 2.0 3-tier `FP16`/`Q8`/`W4_LUT` ANE exporter, `cohere_cpu_head_v2` Matrix8 packer & gated promotion pipeline
  * [`src/asr/parakeet/parakeet_ane.cpp`](../src/asr/parakeet/parakeet_ane.cpp) — Direct `MILBlob v2` builder, MIL safeguards & `_ANEClient` encoder
  * [`src/asr/parakeet/parakeet_coreml.mm`](../src/asr/parakeet/parakeet_coreml.mm) & [`src/asr/cohere/cohere_coreml.mm`](../src/asr/cohere/cohere_coreml.mm) — Public `CoreML.framework` ANE runtimes
  * [`src/asr/int8_gemv.cpp`](../src/asr/int8_gemv.cpp) — P-core L2 NEON `vdotq_s32` TDT LSTM & joint decoder
  * [`src/core/stream.cpp`](../src/core/stream.cpp) & [`src/platform/hud.mm`](../src/platform/hud.mm) — `~90 Hz` speech-band VAD gating & session QoS
  * `Bridge/AneDictateBridge.mm` in the private `ane-dictate-ios` companion repository — Host-app iOS CoreML execution bridge
