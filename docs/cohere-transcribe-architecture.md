# Cohere Transcribe 2.0 (`cohere_asr_v2`) ANE Mixed-Precision & Quantization-Healing Architecture

This document specifies the first-principles integration of **`CohereLabs/cohere-transcribe-2.0`** (`2.0B`, Apache-2.0) and **`cohere-transcribe-2.0-nano`** (`0.45B`, Apache-2.0) across [`src/asr/cohere/`](../src/asr/cohere/), [`python/ane_weights/cohere/`](../python/ane_weights/cohere/), and [`export/cohere_coreml.py`](../export/cohere_coreml.py).

---

## 1. Tensor Topology & Mixed-Precision Partition (`W4` Body + `FP16/Q8` Heads)

`CohereAsrV2ForConditionalGeneration` separates `~92%` of its parameters into a parallel `80 ms`-frame FastConformer encoder (`48L`, `d=1280`, `SwiGLU`, `RMSNorm`, per-head `q_norm`/`k_norm`, 1D `RoPE`) and `~8%` into an `8L` `d=1024` GQA (`8Q/4KV`) decoder plus two mid-encoder alignment heads:

| Subsystem (`python/ane_weights/cohere/spec.py`) | Tensor Role | Precision Tier | Runtime Placement | `2.0B` / `Nano` Footprint |
|---|---|---|---|---:|
| `preprocessor.featurizer.*` + `encoder.pre_encode.*` | `FRONTEND_HEAD` | `FP16` (`FP32` acc) | CPU Accelerate (`16 kHz` -> `128`-Mel -> `8x` Conv2D) | `10.8 MB` / `6.6 MB` |
| `encoder.layers.{0, N-2, N-1}` linears | `ENCODER_BOUNDARY` | `Q8_CHANNEL` | CoreML ANE (`encoder_s0` / `encoder_s1`) | `125.9 MB` / `45.3 MB` |
| `encoder.layers.{1..N-3}` SwiGLU + QKVO + PW1/2 | `ENCODER_BODY` | **`W4_LUT`** (iOS) / **`Q8_CHANNEL`** (Mac) | CoreML ANE (`3 x 16L` zero-copy chained `.mlmodelc` for `2.0B`; `1 x 24L` for `Nano`) | **`944.1 MB`** / **`158.6 MB`** |
| `RMSNorm`, `q_norm`/`k_norm`, BN-folded `depthwise_conv` | `ENCODER_NORM_CONV` | `FP16` | CoreML ANE (in-graph) | `1.4 MB` / `0.4 MB` |
| `aux_ctc.heads.8` + `aux_ctc.boundary_head` + `encoder_bridge` | `ALIGNMENT_HEAD` / `BRIDGE_HEAD` | `Q8_CHANNEL` (CTC) + `FP16` (WB & bridge) | CPU / ANE epilogue (`10 ms` word timestamps) | `24.6 MB` / `15.5 MB` |
| `transf_decoder._decoder.layers.{0..7}` GQA + SwiGLU | `DECODER_BODY` | `Q8_CHANNEL` (Mac) / `W4_LUT` (iOS) | CPU NEON `simd::gemv8` (`int8_gemv.cpp`) | `134.2 MB` / `67.1 MB` |
| `transf_decoder._decoder.embedding.token_embedding` | `TIED_LM_HEAD` | **`FP16`** | CPU Accelerate / ANE (`[16384, 1024]`) | `33.6 MB` / `33.6 MB` |
| **Total Mixed-Precision Footprint** | | | | **`1.27 GB`** / **`327 MB`** |

---

## 2. Mathematical Invariants on Apple Neural Engine

1. **Exact `RMSNorm` Power-of-Two Scale Equivariance (`ane_rmsnorm_exponent_gauge`):**
   Cohere's stock safetensors carries `__metadata__.residual_stream_scale = "64"` ($\lambda = 2^{-6}$) with `rms_norm_eps = 2.44140625e-10` ($2^{-32}$). Because $\text{RMSNorm}_\varepsilon(\lambda x) = \text{RMSNorm}_{\varepsilon / \lambda^2}(x)$, multiplying the residual input by $2^6 = 64$ lifts $\varepsilon$ to $2^{-20} \approx 9.537 \times 10^{-7}$ inside IEEE-754 binary16 normal range with **zero mantissa rounding** and zero `LayerNorm` mean-subtraction cancellation.
2. **1D `RoPE` + Pre-Attention `QK-RMSNorm` Boundedness:**
   Orthogonal $SO(2)$ rotations conserve Euclidean norm ($\lVert R_{m\theta} q \rVert_2 = \lVert q \rVert_2$), bounding pre-softmax attention scores strictly inside `FP16_MAX` without dynamic peak guards.
3. **Deterministic 6-Token Control Prefix (`PromptSpec`):**
   `["▁", "<|startofcontext|>", "<|startoftranscript|>", "<|pnc|>", "<|clean|>" | "<|verbatim|>", "<|lang|>" | "<|unklang|>"]` provides hard language locking when a single language is selected and native code-switching under `<|unklang|>`.

---

## 3. Two-Phase Quantization-Healing FSM (`python/ane_weights/cohere/healing.py`)

All quantization and healing runs strictly from the immutable `model.stock.safetensors` baseline (`inspect_cohere_checkpoint`), driven by the pure deterministic `HealingFSM` (`(HealingState, HealingEvent) -> (HealingState, HealingEffect)`):

1. **`LOCK_STOCK_BASELINE` → `BODY_GPTQ` (`solve_block_gptq_w4`):** Cholesky $\Sigma_X$-GPTQ across multi-condition multilingual human audio (`LibriSpeech` + `MLS-5` + shoebox-RIR cafe babble) solves optimal 16-entry FP16 LUT centroids and Hessian-compensated assignments per 32-row group.
2. **`GPTQ_COMPLETED` → `HEAD_DISTILL` (`teacher_student_kl_loss`):** Freezes quantized `W4` body LUTs and heals `encoder_bridge`, `final_norm` / `RMSNorm` scales, `aux_ctc` / `boundary_head`, and `token_embedding` via temperature-scaled top-$K$ KL distillation (`T = 1.5`, `K = 128`) against the frozen BF16 stock teacher.
3. **`HEAD_DISTILL_COMPLETED` → `BASELINE_LOCKED` → `GATED_PASS` | `ROLLED_BACK`:** Promotes only if paired utterance-level bootstrap (`ane-weights eval compare`) and `forbid_multilingual_regression` pass across all active languages; any numerical fault or multilingual regression restores the stock baseline automatically.
