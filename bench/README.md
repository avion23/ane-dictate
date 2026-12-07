# Latency, WER & Memory Benchmarks (`bench/`)

## What
End-to-end daemon latency, memory RSS/peak-footprint, warm-boot, and word-error-rate verification harness ([`latency.py`](latency.py)) driving the compiled `ane-dictate` binary over its Unix domain socket under `/usr/bin/time -l`.

## Why
Unit tests alone do not catch warm-boot regressions, ANE fallback to CPU/GPU, RSS spikes, or silence/hallucination transcripts on the real multi-process daemon binary.

## How
- **Default workload:** Synthesizes `short_en` (`~5.63 s`) and `long_en` (`~17.93 s`) spoken WAV clips via macOS `say` plus a 2.0 s `-46 dBFS` Gaussian `room_noise.wav`.
- **Execution & assertions:** Starts `ane-dictate serve --no-hotkey`, executes `warmups + runs` (default `2 + 10`) `TRANSCRIBE <wav> auto` socket requests, asserts normalized `word_error_rate <= MAX_BENCH_WER` (`0.15`) on spoken clips (never weak `len(text) > 20` checks!) and empty output (`"OK"`) on room noise.
- **`--multilingual`:** Tests English, German (`say_de`), and French (`say_fr`) phrases against installed system voices, failing loudly if requested voices are missing.
- **Measured Apple M4 Max baseline (Dec 2026):**
  - `parakeet-coreml q4` (default): `17.4 ms` short / `59.5 ms` long (`0.0%` WER), `82–106 ms` warm load, `152–161 MB` RSS.
  - `parakeet-coreml q8`: `15.6 ms` short / `53.7 ms` long (`0.0%` WER), `92–107 ms` warm load, `143 MB` RSS.
  - `parakeet-ane q8`: `16.5 ms` short / `57.1 ms` long (`0.0%` WER), `~12.1 s` cold load, `1.42 GB` RSS.

## Constraints & Invariants
- **Prefix-cache caveat:** Repeating identical WAV requests within a single warm daemon warms the autoregressive LSTM predictor prefix cache, making decoder times reflect steady-state cached prefixes.
- **Strict regression gate:** Supports `--json` output and `--baseline <file> --max-regression-pct <pct>` for CI/release comparisons.
- **Streaming timing contract:** Pair with `eval-stream` (`live_tick_ms = 100 ms`, documented consistently in `python/ane_weights/eval/quality.py`).
