# Latency, WER & Memory Benchmarks (`bench/`)

<div align="center">
<picture>
  <source media="(prefers-color-scheme: dark)" srcset="../assets/perf-latency-dark.svg">
  <source media="(prefers-color-scheme: light)" srcset="../assets/perf-latency-light.svg">
  <img alt="Apple Silicon latency and ANE CPU overlap benchmark" src="../assets/perf-latency-light.svg" width="840">
</picture>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="../assets/perf-accuracy-dark.svg">
  <source media="(prefers-color-scheme: light)" srcset="../assets/perf-accuracy-light.svg">
  <img alt="Noise robustness SNR sweep and non-speech hallucination repair benchmark" src="../assets/perf-accuracy-light.svg" width="840">
</picture>
</div>

## What
End-to-end daemon latency, memory RSS/peak-footprint, warm-boot, and word-error-rate verification harness ([`latency.py`](latency.py)) driving the compiled `ane-dictate` binary over its Unix domain socket under `/usr/bin/time -l`.

## Why
Unit tests alone do not catch warm-boot regressions, ANE fallback to CPU/GPU, RSS spikes, or silence/hallucination transcripts on the real multi-process daemon binary.

## Measured Baseline (Apple M4 Max, `v2` bundles)

| Preset | `short_en` (`5.6 s`) | `long_en` (`17.9 s`, `ANE \|\| CPU`) | Warm Load | Peak Footprint | Room Noise |
|---|---:|---:|---:|---:|---|
| **`cohere-coreml` `q4`** *(unified macOS & iOS, `v2`)* | **`46.4 ms`** (`121×`) | **`133.9 ms`** (`134×`) | `245 ms` | `71–73 MB` (`242 MB` RSS) | PASS (`0` words) |
| **`cohere-coreml` `q4` `v3`** *(MultiFunction `T=32+112` + `Q4_b64` dec)* | **`46.6 ms`** (`121×`) | **`133.5 ms`** (`134×`, Dec `54.5 ms`) | `501 ms` | `102–113 MB` (`198–209 MB` RSS) | PASS (`0` words) |
| `cohere-coreml` `q8` *(retired historical ref.)* | `47.4 ms` (`119×`) | `131.6 ms` (`136×`) | `234 ms` | `62–73 MB` (`242 MB` RSS) | PASS (`0` words) |

Full multilingual quality (`eval_quality_v1`, `locked_strat600`, paired-bootstrap 95% BCa CIs) and real-ANE weight-repair telemetry live in [`docs/cohere-transcribe-architecture.md`](../docs/cohere-transcribe-architecture.md#4-measured-hardware-results-v2-swiglu_down_gauge--160--pw2_down_gauge--40-2026-12-15).

## How
- **Default workload:** Synthesizes `short_en` (`5.63 s`) and `long_en` (`17.93 s`) spoken WAV clips via macOS `say` plus a `2.0 s` `-46 dBFS` Gaussian `room_noise.wav`.
- **Execution & assertions:** Starts `ane-dictate serve --no-hotkey`, executes `warmups + runs` (default `2 + 10`) `TRANSCRIBE <wav> auto` socket requests on `cohere-coreml`, asserts normalized `word_error_rate <= MAX_BENCH_WER` (`0.15`) on spoken clips and empty output (`"OK"`) on room noise.
- **`--multilingual`:** Tests English, German (`say_de`), and French (`say_fr`) phrases against installed system voices, failing loudly if requested voices are missing.

```sh
python3 bench/latency.py --backend cohere-coreml --precision q4
python3 bench/latency.py --backend cohere-coreml --precision q4 --json base_q4.json
python3 bench/latency.py --backend cohere-coreml --precision q4 --baseline base_q4.json --max-regression-pct 10
python3 bench/render_figs.py --check   # verify assets/perf-*.svg match bench/results/v2_m4_max.json
```

## Constraints & Invariants
- **Prefix-cache caveat:** Repeating identical WAV requests within a single warm daemon warms the autoregressive predictor prefix cache, making decoder times reflect steady-state cached prefixes.
- **Strict regression gate:** Supports `--json` output and `--baseline <file> --max-regression-pct <pct>` for CI/release comparisons.
- **Streaming timing contract:** Pair with `eval-stream` (`live_tick_ms = 80 ms`, matching `src/core/audio_constants.hpp`).
