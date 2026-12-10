# ASR Backends & NEON Decoder (`src/asr/`)

## What
Speech recognition backend abstraction ([`transcriber.hpp`](transcriber.hpp)), long-audio chunker ([`long_audio.hpp`](long_audio.hpp)), P-core L2 NEON INT8 GEMV kernel ([`int8_gemv.hpp`](int8_gemv.hpp)), Parakeet TDT 0.6B v3 runtimes (`parakeet/`), and Whistle 80M runtime (`whistle/`). Shared ANE binary16 conversions, `SafetensorsFile`, `MILBlob v2`, and MIL 1.3 IR live in [`../ane/`](../ane/README.md).

## Why
Separates encoder execution (raw private ANE MIL, public CoreML ANE, MLX GPU, or Whistle ANE) behind one single-owner `Transcriber` interface, sharing the mel frontend, NEON SDOT autoregressive joint/LSTM decoder, and custom-vocabulary shallow fusion across macOS and iOS.

## How
- **Public CoreML vs private ANE vs MLX:**
  - `parakeet-coreml` (`parakeet/parakeet_coreml.mm`): `CoreML.framework` (`MLComputeUnitsCPUAndNeuralEngine`), `100%` ANE placement, `~143–145 MB` RSS, `~91–107 ms` warm boot, supports both unified weight-shared `encoder.mlmodelc` (`ct.EnumeratedShapes`) and dual-bucket `encoder_t32.mlmodelc` + `encoder_t112.mlmodelc` (`inspect_parakeet_coreml_plan` accepts `"encoder"`, `"encoder_t32"`, `"encoder_t112"`).
  - `parakeet-ane`: macOS-only direct MILBlob v2 / `_ANEClient` runtime (`0%` GPU, `pread` from `model.safetensors`, `~1.4 GB` RSS, `~12 s` compile on boot).
  - `parakeet-mlx`: GPU Metal runtime (`0.3 s` cold boot for short one-shot CLI tasks).
- **Precision contract:** `Precision` supports **`q8` and `q4` only** (FP16-only CoreML export removed).
- **NEON SDOT INT8 decoder & active-script vocabulary mask (`int8_gemv.cpp` + `parakeet/tdt_decoder.cpp`):** Per-row symmetric INT8 matrix-vector multiply stays in Apple Silicon P-core L2 (`12–18 MB`), cutting autoregressive decode latency **3.6×**, while `build_disallowed_pieces(pieces, LanguageMask)` precomputes disallowed token IDs (`0` per-frame allocations) to mask Cyrillic, Greek, and inactive-language diacritics (`-1e30f`) before `vDSP_maxvi`.
- **Hotwords (`parakeet/vocab_config.hpp` + `parakeet/hotwords.hpp`):** Cold-path plain-text/JSON vocabulary parsing (`vocab_config.cpp`) cleanly split from the zero-allocation flat Aho-Corasick BPE trie (`hotwords.cpp`) with `-6.0` / `-8.0` blank acoustic-plausibility gates + canonical `spoken -> replacement` post-normalization.

## Constraints & Invariants
- **`ANE_DICTATE_COREML_ONLY=1` boundary (`transcriber.cpp`):** Files shared with `ane-dictate-ios` (`../ane/{fp16,safetensors}.cpp`, `int8_gemv.cpp`, `transcriber.cpp`, `parakeet/{vocab_config,frontend,tdt_decoder,hotwords,common,parakeet_coreml}`) must compile cleanly under iOS SDK with zero private `_ANE*` symbols and zero macOS-only APIs.
- **Encoder piece cap (`types.hpp`):** `max_piece_samples = 30 s`; `long_audio` chunks arbitrary-length files at quiet points in constant memory.
- **Zero dependency leaks up the DAG:** `src/asr/` never includes `src/platform/` or `src/daemon/`.
