# CODING_RULES.md — Systems & Data-Oriented Design Charter

Shared engineering invariants across `ane-dictate` and `ane-dictate-ios`, enforced mechanically by CTest (`tests/python/test_coding_rules.py`) and `./scripts/test.sh`.

## 1. Existence & Deletion First
- Every type, state field, abstraction layer, and CLI flag must justify its existence by a concrete invariant violation, wrong output, or missed deadline if deleted.
- Delete superseded or dead paths immediately rather than retaining dormant branches (e.g., no `FP32` `cpu_head.safetensors` export, no `FP32` ANE IOSurface copies, no `FP16`-only CoreML encoder export).

## 2. Physical-Border Module DAG
Folders map 1-to-1 onto physical OS, hardware, and ABI boundaries. Dependencies flow strictly downward:
1. `src/core/`: Pure C++17 domain types, PCM I/O, wait-free SPSC ring, sample window, `LiveStream` FSM, and transcript assembly (`0` Apple framework, GPU, or ANE headers).
2. `src/ane/`: Portable NEON binary16 conversions & 4x4 block transpose (`fp16`), strict `SafetensorsFile` (`safetensors`), canonical `MILBlob v2` packer (`mil_blob`), and MIL 1.3 IR emitter (`mil_ir`). `fp16` and `safetensors` remain 100% iOS-safe (`0` `_ANE*` symbols).
3. `src/asr/`: NEON SDOT INT8 GEMV (`int8_gemv`), quiet-point long-audio chunker (`long_audio`), Parakeet TDT (`parakeet/`), and Whistle (`whistle/`) behind `Transcriber` (`0` includes from `platform/`, `daemon/`, or `cli/`).
4. `src/platform/` & `src/daemon/`: macOS CoreAudio, CGEventTap, AppKit HUD, Unix domain socket IPC, and `kqueue` reactor.
5. `src/cli/`: Composition root (`ane-dictate` binary).

## 3. Data-Oriented Design & Small Regular Interfaces
- Organize hot-path state as contiguous flat arrays (`std::vector<T>`, `std::array<T, N>`, pre-sized scratch structs `MelScratch`, `Subsampling::Scratch`, `PredictorCache`) owned by a single value/instance.
- Zero heap allocations, file stats, or regex compilations inside real-time audio callbacks or per-frame encoder/decoder loops.
- Pass small PODs (`<= 64` bytes) by value and non-owning slices via pointers/spans; keep public headers minimal (`<= 8` entry points per boundary) with cold-path config/JSON parsing split from hot-path execution (`vocab_config` vs. `hotwords`).

## 4. Explicit Finite State Machines & Clock Injection
- Model stateful lifecycles (`LiveStream`, `SessionFsm`) as explicit value-type state machines with exhaustive `switch` statements over `enum class` states/events (zero `-Wswitch` catch-alls, zero shadow booleans).
- Pass monotonic timestamps in as data rather than reading ambient clocks inside pure state transitions.

## 5. Lock-Free Queue-First Concurrency
- **Zero locks or blocking primitives in `src/`:** `std::mutex`, `std::recursive_mutex`, `std::shared_mutex`, `std::lock_guard`, `std::unique_lock`, `std::condition_variable`, `pthread_mutex_t`, `os_unfair_lock`, and `dispatch_semaphore_t` are forbidden.
- Use single-owner event loops (`kqueue` / serial dispatch queues), wait-free SPSC audio rings (`SpscQueue`), and explicit non-blocking overflow policies (latest-wins, priority-coalesce, or immediate `try_push() == false` load-shedding—never blocking backpressure).

## 6. Numerical Precision by Hardware Role
- **Disk weights:** `Q8` (INT8), `Q4` (4-bit LUT), or `FP16` (`cpu_head.safetensors` is strictly `F16`; `MILBlob v2` enforces `< 2^32 - 1` bytes for `aned`).
- **ANE IOSurfaces (`paoloanzn/ane-native` & CoreML):** Strictly planar `(1, C, 1, T)` IEEE binary16 (`ANE_FP16` / `MLMultiArrayDataTypeFloat16`). Convert `float <-> uint16_t` via NEON (`to_f16_bits`, `transpose_planar_f16_bits_to_row_checked`) outside `IOSurfaceLock` with explicit `Inf`/`NaN` ingress/egress rejection, then transfer raw binary16 via `write_f16` / `read_f16`.
- **CPU reductions:** Keep `FP32` strictly in registers/scratch buffers where numerical conditioning requires it (STFT power, Welford `per_feature` variance, LayerNorm, softmax, LSTM/TDT joint accumulation).
