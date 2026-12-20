# AGENTS.md

Concise engineering laws for `ane-dictate`. Mechanically enforced DAG, lock-free, and surface rules live in [`CODING_RULES.md`](CODING_RULES.md) (`tests/python/test_coding_rules.py`).

## First-Principles Discipline
1. **Existence & constraints:** Confirm the defect exists and state exact failure modes before editing.
2. **Math invariants:** Verify numerical/algebraic bounds (RMSNorm/LayerNorm variance, gauges, ANE `±32,768` MAC, Hessian PD) before changing math or weights.
3. **Space-time optimality:** Reason about L2/SRAM residency, zero-alloc hot paths, and ANE tensor shapes first.
4. **Data-oriented ownership:** Compact regular types, single RAII owner, zero mutable globals, exhaustive `enum class` FSMs (zero `-Wswitch` catch-alls).
5. **Reality-verified proof:** Prove every change with real builds, real inputs, and failing-before / passing-after tests.

## Scope, Engine Tier & Branch Discipline
- **Cohere Transcribe 2.0 (`q4`) is the sole runtime engine & bundle:** `cohere-coreml` (`src/asr/cohere/`, `export/cohere_coreml.py`, `python/ane_weights/cohere/`) ships one unified `q4` (`coreml_q4`) bundle across macOS and `dictate_ffi` / iOS. Retired legacy exporters and separate `q8` bundle shipping are historical-only and never shipped.
- **1 defect = 1 minimal branch:** Never bundle speculative P2 polish or refactors into P0 fix branches. Commit shared interface contracts first before spawning parallel workers.

## C++17 & Concurrency
- **Zero locks:** Never use mutexes, locks, or condition variables. Use single-owner actors/event loops, wait-free SPSC audio rings, and tiny bounded control queues (`cap 3–4`) with explicit **non-blocking** overflow policies (atomic mailbox coalesce, latest-wins overwrite, or fail-fast `try_push() == false` / drop counter — never blocking/spinning backpressure).
- **Zero copies & narrow scope:** Pass PODs `<= 64 B` by value; use `std::span`, `std::string_view`, and moves; early returns; touch only what's needed.

## Failure Discipline & Tests
- **Mandatory log-first verification:** Never diagnose live daemon, audio, or IPC bugs by guessing from source alone; inspect real runtime logs first (`ane-dictate doctor --trace`, `/opt/homebrew/var/log/ane-dictate.log`, macOS unified logs via `/usr/bin/log show`) and prove zero errors/drops before and after fixing.
- **Zero silent fallbacks:** Missing LUTs, manifests, binaries, non-finite (`NaN`/`Inf`) metrics, or invalid group divisibility must fail loudly unless explicitly opted in.
- **Never weaken tests:** Never relax assertions, widen tolerances, or turn errors/skips into `exit 0` / fake `exit 77` without user approval.
- **Zero audible MacBook output:** Never invoke `afplay`, `ffplay`, `say` without `-o <file>` / `-v ?`, or any macOS speech/sound playback API during tests, benchmarks, or live-mic checks.

## Evaluation & Statistical Gating
- **`LiveStream` threshold gate:** Before changing `word_pause`, `right_horizon`, `fast_horizon`, `fast_confidence`, `active_agreement`, `timed_context`, or `live_tick_ms`, attach `ane-weights eval compare` paired-bootstrap 95% CI on `eval_quality_v1` AND pass `tests/python/test_live_final_word_gate.py`.
- **Three WERs per language:** Score in each clip's language (`asr_metrics.score_row`, `language=`); report raw `wer_pct`, diacritic-preserving `norm_wer_pct`, and `open_asr_wer_pct` (only `open_asr_wer_pct` compares to `arXiv:2509.14128v2` Tables 11–13). Never run non-English text through English ITN.
- **Resolution & paired CIs:** Quote reference-word count `N` with every WER. Deltas `< 100/N` are unmeasured; better/worse claims require `ane-weights eval compare` / `--compare` with a paired-bootstrap 95% CI excluding zero (Wilson CIs on small sets).
- **Hypotheses as written:** Never strip fillers before WER. Keep `asr_metrics.is_hesitation_token` language rules tested in `tests/python/test_prior_and_eval.py` (`um`/`er` are words in `de`/`nl`).
- **Gated promotion & acoustic robustness:** Gate Cohere exports, gauge scales, and tiering policies through `ane-weights cohere-pipeline` (`python/ane_weights/cohere/pipeline.py`, [`docs/cohere-transcribe-architecture.md`](docs/cohere-transcribe-architecture.md), `tests/python/test_cohere_pipeline.py`). Use `eval quality --snr-sweep` (`25/10/5/0/-5 dB`) for noise claims and keep `1.0 s` overlap + word-LCS merging (`src/asr/transcriber.cpp`, `src/asr/long_audio.cpp`) tested.

## CoreML / ANE Weight Pipelines
- **Vocab-verified token IDs:** Ban magic hardcoded token indices in `export/` and `src/asr/cohere/`; resolve every special/punctuation token ID from the bundle's tokenizer/vocab and verify round-trip decoding.
- **Precisions & surfaces:** Runtime/FFI/shipped bundle precision is unified on `q4` (`coreml_q4`, with internal op-level 3-tier `FP16`/`Q8_CHANNEL`/`W4_LUT` protection across macOS and iOS; separate `q8` bundle shipping was retired). All ANE IOSurfaces run in planar binary16 (`write_f16` / `read_f16`). Cohere `cohere_cpu_head_v3` (`96.8 MiB`, shipped default) packs decoder layers into block-64 `Q4_b64` `Matrix4` + `Matrix8` `lm_head` + exact `F32` `SpecialEmbedTable` (and `FP16` `sub.out.w` zero-copy `mmap` views), alongside legacy `cohere_cpu_head_v2` (`159.1 MiB`, pre-quantized per-row `Matrix8` `I8` + `F32` scales + `F32` `SpecialEmbedTable`). Never reintroduce `FP32` `cpu_head` or `FP32` ANE copies.
- **Parity & gates:** Match GPTQ calibration to deployed `RMSNorm` / `LnGuard` scales, audit exported `.mlmodelc` directly from `model.mil` + `weights/weight.bin` (`python/ane_weights/mil_audit.py`), and gate Cohere re-exports through `ane-weights cohere-pipeline` (ANE `Q8` `fp8 < 150` MAC law, vitality, allowlist, Jetsam budget).

## Docs & Benchmarks
- Keep `README.md`, `docs/ane-hardware.md`, `docs/cohere-transcribe-architecture.md`, and `docs/weight-optimization.md` synced with CLI flags, architecture, and freshly measured runs. Never cite unmeasured or stale numbers.
