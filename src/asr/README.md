# ASR Backend & NEON Decoder (`src/asr/`)

## What
Speech recognition abstraction ([`transcriber.hpp`](transcriber.hpp)), canonical CoreML bundle manifest inspector ([`bundle_manifest.hpp`](bundle_manifest.hpp)), long-audio chunker ([`long_audio.hpp`](long_audio.hpp)), P-core L2 NEON INT8 GEMV kernel ([`int8_gemv.hpp`](int8_gemv.hpp)), and the **Cohere Transcribe 2.0** (`2.0B`, 48L) CoreML ANE + GQA NEON runtime (`cohere/`). Shared ANE binary16 conversions and `SafetensorsFile` live in [`../ane/`](../ane/README.md).

## Why
Keeps the single-owner `Transcriber` interface cleanly separated from CoreML ANE encoder execution (`cohere/cohere_coreml.mm`) and the zero-copy `mmap` NEON SDOT INT8 decoder (`cohere/cohere_cpu.cpp`) across macOS and iOS.

## How
- **Public CoreML ANE (`cohere-coreml`):** `CoreML.framework` (`MLComputeUnitsCPUAndNeuralEngine`, `0%` GPU), supporting K-stage zero-copy `IOSurface`-chained `encoder_s{0..K-1}_t{32,112}.mlmodelc` (`48L` 2.0B `3 × 16L`, `5,583/5,583` ANE ops, with sequential cold-compile release on iOS) as well as single-stage `encoder_t{32,112}.mlmodelc` layouts, paired with a fused `8L` `8Q/4KV` GQA SwiGLU NEON INT8 decoder, Viterbi `L2` cross-attention word timestamps, and 6-token `<|clean|>` / `<|pnc|>` / `<|unklang|>` prompt control.
- **Heterogeneous `ANE || CPU` pipelining (`transcriber.cpp` + `long_audio.cpp` + `cohere/cohere_coreml.mm`):** Both in-memory `Transcriber::words()` and constant-memory streaming `transcribe_long()` overlap piece `k + 1`'s 100%-ANE encoder stages with piece `k`'s split-cluster `6L GEMV / 8L GEMM` (`perf_lanes()` clamped `1..8`) `Q4_b64` (`Matrix4` layers + `Matrix8` `lm_head`, `cohere_cpu_head_v3`) GQA decode while holding at most one piece + lookahead of PCM in RAM.
- **Precision contract:** `Precision` supports **`q4` only** (unified Cohere Transcribe 2.0 Q4 bundle with internal op-level `FP16`/`Q8_CHANNEL`/`W4_LUT` protection).
- **NEON SDOT decoder (`int8_gemv.cpp` + `cohere/cohere_cpu.cpp`):** Zero-copy `mmap` block-64 `Q4_b64` (`Matrix4View`, `gemv4_b64`/`gemm4_b64`) + per-row symmetric INT8 (`Matrix8View`, `gemv8_b64`/`gemm8_b64`), bit-exact self-speculative live prefix batching (`max_spec_draft_tokens = 42`), `ScratchShareGuard` zero-RAM scratch aliasing, and straggler-free `LaneTeam::parallel_for_steal` `QOS_CLASS_USER_INTERACTIVE` workers (`6L` single-L2-cluster GEMV / `8L` dual-cluster GEMM).

## Constraints & Invariants
- **Portable CoreML-only runtime:** `../ane/{fp16,safetensors}.cpp`, `int8_gemv.cpp`, `bundle_manifest.cpp`, `long_audio.cpp`, `transcriber.cpp`, and `cohere/{cohere_cpu.cpp,cohere_coreml.mm}` compile cleanly under macOS and iOS SDKs with zero private `_ANE*` symbols, zero MLX headers, and zero macOS-only APIs.
- **Encoder piece cap (`types.hpp`):** `max_piece_samples = 30 s`; `long_audio` chunks arbitrary-length files at quiet points in constant memory.
- **Zero dependency leaks up the DAG:** `src/asr/` never includes `src/ffi/`, `src/platform/`, `src/daemon/`, or `src/cli/`.
