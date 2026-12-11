# AGENTS.md

Engineering and operational guidelines for `ane-dictate`. See [`CODING_RULES.md`](CODING_RULES.md) for the mechanically enforced module-DAG, lock-free, and precision rules (`tests/python/test_coding_rules.py`).

## First-Principles Implementation Discipline

Work through complex design, algorithm, or systems changes in five explicit steps:

1. **Existence & logical constraints:** Confirm the problem actually exists in this codebase and define the exact invariants and failure modes before writing code.
2. **Mathematical foundations:** State and verify the algebraic, numerical, or signal-processing invariants (e.g., LayerNorm variance bounds, gauge invariances, GPTQ Hessian positive-definiteness) before editing transforms or runtime code.
3. **Space-time optimality:** Reason about memory residency, zero-allocation hot paths, ANE tensor shapes, and asymptotic bounds before optimizing.
4. **Data-oriented design & small regular interfaces:** Model state with compact, regular types and explicit ownership rather than ad-hoc flags and scattered locks.
5. **Verified implementation:** Prove every change with real builds, real inputs, and failing-before / passing-after tests.

## C++17 & Systems Standards

- **Defensive programming & minimal scope:** Validate boundaries explicitly, keep helper functions concise and single-purpose, prefer early returns, and leave unrelated code untouched.
- **Zero mutable globals & single ownership:** Never introduce mutable global state. Every resource (audio queues, sockets, CoreML/ANE plans, threads, session state) has a single clear owner with deterministic RAII lifetime.
- **Lock-free queue-first concurrency:** Avoid mutexes, locks, and condition variables (`std::mutex`, `lock_guard`, `unique_lock`, `condition_variable`). Disentangle threads with single-owner actors/event loops communicating through small bounded non-blocking control queues (typically capacity 3–4) and wait-free SPSC rings for real-time audio. Distinguish **non-blocking rejection / load-shedding** from **blocking backpressure**: never block or spin a producer when a bounded queue is full (blocking backpressure reproduces lock contention, priority inversion, and deadlock risk); instead, apply an explicit non-blocking overflow policy — priority-coalesce (atomic mailbox), latest-wins overwrite (snapshots/meters), or immediate fail-fast rejection (`try_push() == false` signaling backpressure to the caller, or drop-with-counter on real-time audio threads).
- **Value semantics & zero unnecessary copies:** Pass small PODs (`<= 64` bytes) by value. Use `std::span`, `std::string_view`, and move semantics (`std::move` / `std::exchange`) instead of copying buffers or vectors.
- **Explicit FSMs with exhaustive switches:** Model stateful lifecycles (streaming, daemon sessions, HUD states) as pure explicit state machines with exhaustive `switch` statements over `enum class` states and events (zero `-Wswitch` catch-alls). Keep state transitions inside a single owner thread without unlocked shadow booleans.

## Failure Discipline & Test Integrity

- **Zero silent fallbacks:** Missing hardware LUTs, missing dataset manifests, invalid quantization group divisibility, non-finite (`NaN`/`Inf`) numeric metrics, missing binaries, or broken OS dependencies must fail loudly unless an explicit opt-in flag is provided by the caller.
- **Never weaken tests without user approval:** Never relax assertions, widen tolerances, catch errors into fake skips (`exit 77`), or turn a skipped check into `exit 0` to make a test suite appear green.

## Evaluation & Statistical Gating Rules

- **Dual OpenASR normalizer, three WERs:** Score every clip in its own language (`asr_metrics.score_row`, `language=`). Report raw `wer_pct`, diacritic-preserving `norm_wer_pct` and Hugging Face OpenASR-normalized `open_asr_wer_pct` side by side; never run non-English text through the English ITN rules, and compare against `arXiv:2509.14128v2` Tables 11–13 only through `open_asr_wer_pct`.
- **No claim below the denominator's resolution:** State reference-word counts with every WER. A difference smaller than `one_word_quantum_pct` (`100 / N`) is not a measurement; "better" or "worse" between two runs requires `ane-weights eval quality --compare BASELINE.json` (`asr_metrics.paired_wer_bootstrap`) with a 95% interval that excludes zero, and small sets are quoted with their Wilson interval.
- **Hypotheses are scored as written:** Never strip fillers from a hypothesis before WER. `asr_metrics.is_hesitation_token` / `count_leaked_fillers` follow `src/asr/parakeet/tdt_decoder.cpp::is_hesitation` (`um` / `er` are words in `de` and `nl`); change both together.
- **Fitness has no free axes:** `StageFitness` terms must be continuous and non-decreasing in every error (no zero-gradient dead zone such as the former `[0, 650 ms]` lag term); an axis that was not measured is `None`, never `0`; `GATE_CALIBRATION` rolls back any measured multilingual or severe-noise WER regression. Update `FITNESS_FORMULA`, [`docs/weight-optimization.md`](docs/weight-optimization.md#scalar-composite-fitness--gate-tolerances) and `tests/python/test_pipeline.py` with any weight change.
- **Noise and long audio are part of quality:** Use `ane-weights eval quality --snr-sweep` (`25 / 10 / 5 / 0 / -5 dB`) for robustness claims, and keep long-audio cuts on the adaptive `1.0 s` overlap with timestamp-anchored word-LCS merging (`src/asr/transcriber.cpp`, `src/asr/long_audio.cpp`) covered by tests when changing chunking.

## CoreML / ANE Weight Pipeline Rules

- **Supported precisions & binary16 surfaces:** CoreML export and weight optimization support `q4` (4-bit LUT) and `q8` (INT8) encoder precisions only, Parakeet `cpu_head.safetensors` is exported strictly in validated `F16` (`43.61 MB`) while Cohere `cpu_head.safetensors` (`cohere_cpu_head_v2`) stores pre-quantized per-row `Matrix8` (`I8` + `F32` scales) plus an exact `F32` special-token override table, and all ANE IOSurfaces (`parakeet-ane`, `whistle`, `parakeet-coreml`, `cohere-coreml`) execute and transfer in planar IEEE binary16 (`write_f16` / `read_f16`). Do not reintroduce `FP32` `cpu_head` exports or `FP32` ANE surface copies.
- **Calibration & auditing parity:** Ensure GPTQ calibration matches the deployed `LnGuard` policy and threads `override_biases` (`joint.enc.bias`) cleanly into exported CoreML graphs; verify exported bundles directly from `model.mil` and `weights/weight.bin` descriptors rather than copying pre-export FP32 statistics.

## Documentation & Benchmark Synchronization

- Keep `README.md`, `docs/ane-hardware.md`, and `docs/weight-optimization.md` synchronized with actual CLI flags, runtime architecture, checkpoint provenance, and freshly measured benchmark runs (`bench/latency.py` and `ane-dictate`). Never cite unmeasured or stale numbers.
