# ASR Backends & NEON Decoder (`src/asr/`)

## What
Speech recognition backend abstraction ([`transcriber.hpp`](transcriber.hpp)), long-audio chunker ([`long_audio.hpp`](long_audio.hpp)), P-core L2 NEON INT8 GEMV kernel ([`int8_gemv.hpp`](int8_gemv.hpp)), Cohere Transcribe 2.0 (`2.0B` 48L & `Nano` 24L) CoreML ANE + GQA NEON runtime (`cohere/`), Parakeet TDT 0.6B v3 runtimes (`parakeet/`), and Whistle 80M runtime (`whistle/`). Shared ANE binary16 conversions, `SafetensorsFile`, `MILBlob v2`, and MIL 1.3 IR live in [`../ane/`](../ane/README.md).

## Why
Separates encoder execution (raw private ANE MIL, public CoreML ANE, MLX GPU, or Whistle ANE) behind one single-owner `Transcriber` interface, sharing the mel frontend, NEON SDOT autoregressive joint/LSTM decoder, and custom-vocabulary shallow fusion across macOS and iOS.

## How
- **Public CoreML vs private ANE vs MLX:**
  - `cohere-coreml` (`cohere/cohere_coreml.mm` + `cohere/cohere_cpu.cpp`): `CoreML.framework` (`MLComputeUnitsCPUAndNeuralEngine`, `0%` GPU), supporting single-stage `encoder_t{32,112}.mlmodelc` (`24L` Nano, `2,240/2,240` ANE ops) and K-stage zero-copy `IOSurface`-chained `encoder_s{0..K-1}_t{32,112}.mlmodelc` (`48L` 2.0B `3 × 16L`, `5,439/5,439` ANE ops, with sequential cold-compile release on iOS) paired with a fused `4L`/`8L` `8Q/4KV` GQA SwiGLU NEON INT8 decoder, Viterbi `L2` cross-attention word timestamps, and 6-token `<|clean|>` / `<|pnc|>` / `<|unklang|>` prompt control.
  - `parakeet-coreml` (`parakeet/parakeet_coreml.mm`): `CoreML.framework` (`MLComputeUnitsCPUAndNeuralEngine`), `100%` ANE placement (`2,126/2,126` ops in 3-bucket `q4`), supports both unified weight-shared `encoder.mlmodelc` (`ct.EnumeratedShapes`, `T ∈ {32, 64, 112}`) and separate fixed-shape buckets (`encoder_t{32,64,112}.mlmodelc`; `inspect_parakeet_coreml_plan` accepts `"encoder"`, `"encoder_t32"`, `"encoder_t64"`, `"encoder_t112"`).
  - `parakeet-ane`: macOS-only direct MILBlob v2 / `_ANEClient` runtime (`0%` GPU, `pread` from `model.safetensors`, `~12 s` compile on boot).
  - `parakeet-mlx`: GPU Metal runtime (`0.29 s` warm boot for short one-shot CLI tasks).
- **Precision contract:** `Precision` supports **`q8` and `q4` only** (FP16-only CoreML export removed).
- **NEON SDOT INT8 decoder & active-script vocabulary mask (`int8_gemv.cpp` + `parakeet/tdt_decoder.cpp`):** Per-row symmetric INT8 matrix-vector multiply stays in Apple Silicon P-core L2 (`12–18 MB`), cutting autoregressive decode latency **3.6×**, while `build_disallowed_pieces(pieces, LanguageMask)` precomputes disallowed token IDs (`0` per-frame allocations) to mask Cyrillic, Greek, and inactive-language diacritics (`-1e30f`) before `vDSP_maxvi`.
- **Hotwords (`parakeet/vocab_config.hpp` + `parakeet/hotwords.hpp`):** Cold-path plain-text/JSON vocabulary parsing (`vocab_config.cpp`) cleanly split from the zero-allocation flat Aho-Corasick BPE trie (`hotwords.cpp`) with `-6.0` / `-8.0` blank acoustic-plausibility gates + canonical `spoken -> replacement` post-normalization.

## Constraints & Invariants
- **`ANE_DICTATE_COREML_ONLY=1` boundary (`transcriber.cpp`):** Portable CoreML-only targets (`../ane/{fp16,safetensors}.cpp`, `int8_gemv.cpp`, `bundle_manifest.cpp`, `long_audio.cpp`, `transcriber.cpp`, `cohere/{cohere_cpu.cpp,cohere_coreml.mm}`, `parakeet/{vocab_config,frontend,tdt_decoder,hotwords,common,parakeet_coreml}`) must compile cleanly under macOS and iOS SDKs with zero private `_ANE*` symbols and zero macOS-only APIs.
- **Encoder piece cap (`types.hpp`):** `max_piece_samples = 30 s`; `long_audio` chunks arbitrary-length files at quiet points in constant memory.
- **Zero dependency leaks up the DAG:** `src/asr/` never includes `src/platform/` or `src/daemon/`.
