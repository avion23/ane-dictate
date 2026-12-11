# Latency, WER & Memory Benchmarks (`bench/`)

## What
End-to-end daemon latency, memory RSS/peak-footprint, warm-boot, and word-error-rate verification harness ([`latency.py`](latency.py)) driving the compiled `ane-dictate` binary over its Unix domain socket under `/usr/bin/time -l`.

## Why
Unit tests alone do not catch warm-boot regressions, ANE fallback to CPU/GPU, RSS spikes, or silence/hallucination transcripts on the real multi-process daemon binary.

## How
- **Default workload:** Synthesizes `short_en` (`~5.6 s`) and `long_en` (`~17.9 s`) spoken WAV clips via macOS `say` plus a 2.0 s `-46 dBFS` Gaussian `room_noise.wav`.
- **Execution & assertions:** Starts `ane-dictate serve --no-hotkey`, executes `warmups + runs` (default `2 + 10`) `TRANSCRIBE <wav> auto` socket requests across `cohere-coreml`, `parakeet-coreml`, `parakeet-ane`, `parakeet-mlx`, or `whistle`, asserts normalized `word_error_rate <= MAX_BENCH_WER` (`0.15`) on spoken clips (never weak `len(text) > 20` checks!) and empty output (`"OK"`) on room noise.
- **`--multilingual`:** Tests English, German (`say_de`), and French (`say_fr`) phrases against installed system voices, failing loudly if requested voices are missing.
- **Measured Apple M4 Max baseline (see [README](../README.md#benchmarks)):**
  - `cohere-coreml q8` (`2.0B`): `64.85 ms` short / `290.5 ms` long (`0.0%` WER), `192 ms` warm load, `282 MB` peak.
  - `cohere-coreml q4` (`2.0B`): `99.3 ms` short / `295.2 ms` long (`0.0%` WER), `194 ms` warm load, `287 MB` peak.
  - `parakeet-coreml q4` (default): `16.6–18.2 ms` short / `52.1 ms` long (`0.0%` WER), `87–114 ms` warm load, `164–174 MB` peak.
  - `parakeet-ane q8`: `16.5 ms` short / `57.1 ms` long (`0.0%` WER), `12.1–12.3 s` compile, `1.42 GB` peak.

## Constraints & Invariants
- **Prefix-cache caveat:** Repeating identical WAV requests within a single warm daemon warms the autoregressive predictor prefix cache, making decoder times reflect steady-state cached prefixes.
- **Strict regression gate:** Supports `--json` output and `--baseline <file> --max-regression-pct <pct>` for CI/release comparisons.
- **Streaming timing contract:** Pair with `eval-stream` (`live_tick_ms = 80 ms`, matching `src/core/audio_constants.hpp`).
