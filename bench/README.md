# Latency, WER & Memory Benchmarks (`bench/`)

## What
End-to-end daemon latency, memory RSS/peak-footprint, warm-boot, and word-error-rate verification harness ([`latency.py`](latency.py)) driving the compiled `ane-dictate` binary over its Unix domain socket under `/usr/bin/time -l`.

## Why
Unit tests alone do not catch warm-boot regressions, ANE fallback to CPU/GPU, RSS spikes, or silence/hallucination transcripts on the real multi-process daemon binary.

## How
- **Default workload:** Synthesizes `short_en` (`~5.6 s`) and `long_en` (`~17.9 s`) spoken WAV clips via macOS `say` plus a 2.0 s `-46 dBFS` Gaussian `room_noise.wav`.
- **Execution & assertions:** Starts `ane-dictate serve --no-hotkey`, executes `warmups + runs` (default `2 + 10`) `TRANSCRIBE <wav> auto` socket requests on `cohere-coreml`, asserts normalized `word_error_rate <= MAX_BENCH_WER` (`0.15`) on spoken clips (never weak `len(text) > 20` checks!) and empty output (`"OK"`) on room noise.
- **`--multilingual`:** Tests English, German (`say_de`), and French (`say_fr`) phrases against installed system voices, failing loudly if requested voices are missing.
- **Measured Apple M4 Max baseline (see [README](../README.md#benchmarks)):**
  - `cohere-coreml q8` (`2.0B`, default): `46.75 ms` short / `131.95 ms` long (`0.0%` WER), `261 ms` warm load, `60–76 MB` peak (`229–245 MB` RSS).
  - `cohere-coreml q4` (`2.0B`): `46.90 ms` short / `136.60 ms` long (`0.0%` WER), `239 ms` warm load, `60–74 MB` peak (`229–243 MB` RSS).
  - `cohere-coreml q4` (`Nano`): `13.45 ms` short / `50.45 ms` long (`0.0%` WER), `114 ms` warm load, `52–68 MB` peak (`171–186 MB` RSS).

## Constraints & Invariants
- **Prefix-cache caveat:** Repeating identical WAV requests within a single warm daemon warms the autoregressive predictor prefix cache, making decoder times reflect steady-state cached prefixes.
- **Strict regression gate:** Supports `--json` output and `--baseline <file> --max-regression-pct <pct>` for CI/release comparisons.
- **Streaming timing contract:** Pair with `eval-stream` (`live_tick_ms = 80 ms`, matching `src/core/audio_constants.hpp`).
