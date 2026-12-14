<div align="center">
<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/logo-dark.svg">
  <source media="(prefers-color-scheme: light)" srcset="assets/logo-light.svg">
  <img alt="ane-dictate — Native local live dictation for Apple silicon" src="assets/logo-light.svg" width="380">
</picture>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/hud-preview-dark.svg">
  <source media="(prefers-color-scheme: light)" srcset="assets/hud-preview-light.svg">
  <img alt="ane-dictate floating Liquid Glass HUD preview" src="assets/hud-preview-light.svg" width="600">
</picture>
</div>

---

`ane-dictate` runs local push-to-talk dictation on the Apple Neural Engine, typing words directly at your macOS cursor with zero GPU usage and without touching the clipboard. Powered by **Cohere Transcribe 2.0** (`cohere-coreml`, `2.0B` & `Nano`, 14 languages) on public `CoreML.framework` ANE + a NEON INT8 CPU decoder.

## Quickstart

```sh
brew tap avion23/ane-dictate https://github.com/avion23/ane-dictate
brew install avion23/ane-dictate/ane-dictate
ane-dictate download                     # Cohere Transcribe 2.0 Q8 (or --model cohere-q4 | cohere-nano)
brew services start ane-dictate && ane-dictate doctor
```

1. Allow `ane-dictate` in **System Settings → Privacy & Security → Accessibility** (`ane-dictate doctor` checks hotkey attachment).
2. Press **F18** or **Ctrl+Cmd+D** to toggle dictation; **Escape** cancels. Optional MacBook dictation-key remap: `python3 "$(brew --prefix)/share/ane-dictate/scripts/keymap.py" apply`.

<details>
<summary><strong>Keep Accessibility permission across Homebrew upgrades</strong></summary>

```sh
"$(brew --prefix)/share/ane-dictate/scripts/sign_local.sh" --init   # once: creates local keychain identity & signs
brew services restart ane-dictate                                  # re-run sign_local.sh (no --init) after upgrades
```
</details>

## Benchmarks

Apple M4 Max ([`bench/latency.py`](bench/latency.py) warm medians; [`ane-weights eval quality --snr-sweep`](python/ane_weights/eval/quality.py) 67 speech + 2 non-speech clips, `N = 1,301` ref words, `0` non-speech insertions; multilingual `locked_strat600` 598 clips, `N = 11,949` OpenASR words):

| Backend | `short_en` (`5.6 s`) | `long_en` (`17.9 s`) | Warm Boot | Peak Footprint | `eval_quality_v1` OpenASR WER (`N = 1,301`) | `locked_strat600` OpenASR WER (`N = 11,949`) | GPU |
|---|---:|---:|---:|---:|---:|---:|---|
| `cohere-coreml` `2.0B q8` `v2` *(default)* | `46.75 ms` | `131.95 ms` | `261 ms` | `76 MB` | **`4.30%`** batch *(raw `5.76%`, norm `4.30%`)* | **`4.81%`** batch *(raw `5.05%`, norm `4.95%`)* | `0%` |
| `cohere-coreml` `2.0B q4` `v2` | `46.90 ms` | `136.60 ms` | `239 ms` | `74 MB` | **`5.07%`** batch *(raw `6.53%`, norm `5.07%`)* | **`4.83%`** batch *(raw `5.11%`, norm `4.98%`)* | `0%` |
| `cohere-coreml` `Nano q4` `v2` | `13.45 ms` | `50.45 ms` | `114 ms` | `68 MB` | `6.38%` batch *(`--lang en`; `6.84%` `auto`)* | — | `0%` |

All four promoted `v2` bundles (`2.0B q8`/`q4` at `5,583 / 5,583` `100%` ANE ops and `Nano q8`/`q4` at `2,312 / 2,312` `100%` ANE ops; `SWIGLU_DOWN_GAUGE = 16.0` + `PW2_DOWN_GAUGE = 4.0` + exact FP16 RoPE tables) verify **`0` Inf / `0` NaN** on M4 Max ANE and pass zero-exemption `ane-weights cohere-pipeline verify --verify-sha256` + paired-bootstrap 95% BCa non-inferiority gates (`q8_v2` vs `q4_v2` on `locked_strat600`: `-0.02 pp` OpenASR WER, 95% BCa `[-0.18, +0.16]`, `p = 0.92`; see [`docs/cohere-transcribe-architecture.md`](docs/cohere-transcribe-architecture.md)).

<details>
<summary><strong>Reproduce benchmarks</strong></summary>

```sh
python3 bench/latency.py --backend cohere-coreml --precision q8
python3 bench/latency.py --backend cohere-coreml --precision q8 --json base.json --baseline base.json --max-regression-pct 10
uv run ane-weights eval quality --snr-sweep --model "$HOME/Library/Application Support/ane-dictate/cohere" --configs cohere-coreml:q8:batch cohere-coreml:q8:live
```
</details>

## Architecture

Dependencies flow strictly downward across three module layers:

- **Core & ANE primitives ([`src/core/`](src/core/README.md), [`src/ane/`](src/ane/README.md)):** Pure C++17 streaming FSM, wait-free audio rings, and portable binary16/`SafetensorsFile` tensor I/O with zero upward framework dependencies and zero private ANE symbols.
- **ASR runtime & macOS adapters ([`src/asr/`](src/asr/README.md), [`src/daemon/`](src/daemon/README.md)):** Single-owner `cohere-coreml` `Transcriber` (`CoreML.framework` ANE encoder + NEON INT8 GQA decoder) driven by a lock-free `kqueue` daemon, CoreAudio capture, `CGEventTap`, and HUD (`src/platform/` -> `src/cli/`).
- **Embeddable C FFI & invariants ([`src/ffi/dictate_ffi.h`](src/ffi/dictate_ffi.h), [`CODING_RULES.md`](CODING_RULES.md)):** Portable CoreML-only C11 FFI in `dictate_ffi.h` shared across macOS and iOS; tooling docs live in [`bench/`](bench/README.md) and [`python/ane_weights/`](python/ane_weights/README.md).

## Design & Trade-offs

- **Public CoreML ANE by default ([`docs/cohere-transcribe-architecture.md`](docs/cohere-transcribe-architecture.md)):** `CoreML.framework` (`MLComputeUnitsCPUAndNeuralEngine`) places the entire encoder on the ANE while `aned` keeps weights out of caller RSS (unlike in-memory MIL).
- **Overflow-safe ANE numerics ([`docs/ane-hardware.md`](docs/ane-hardware.md)):** M2+ ANE MACs accumulate in 32-bit signed fixed point (`±32,768` sticky `±Inf`), while ANE `INT8` enforces a `16×` input pre-scale cliff at `|x_j| >= 4,096` (`2^12`) and an M4 `INT8` MAC ceiling at `|q @ x| = 2,096,128 = 65,504 × 32`. Peak-guarded `RMSNorm`, exact `SWIGLU_DOWN_GAUGE = 16.0` and `PW2_DOWN_GAUGE = 4.0`, exact FP16 RoPE tables, and selective `FP16`/`Q8`/`W4_LUT` tiering prevent saturation across all 48 layers.
- **SRAM-bounded chunking & `ANE || CPU` pipelining ([`docs/weight-optimization.md`](docs/weight-optimization.md)):** Fixed `T ∈ {32, 64, 112}` buckets keep attention maps inside on-chip SRAM without DRAM spills, while constant-memory long-audio transcription overlaps piece `k + 1`'s ANE encoder with piece `k`'s P-core GQA decode, cuts near quiet windows, and merges speech seams via timestamped word LCS.
- **Lock-free streaming, speculative P-core decoding & verified AX injection:** `LiveStream` gates silent pauses to `0%` ANE duty cycle, `CohereDecoder` verifies prior-tick prefix tokens in one batched `gemm8` pass across straggler-free `QOS_CLASS_USER_INTERACTIVE` `LaneTeam` workers with zero mutexes, and text commits inject atomically via verified `AXUIElement` selection edits (with `CGEvent` fallback).

## Configuration

Optional `~/.config/ane-dictate/config` (precedence: CLI > `ANE_DICTATE_*` env > config > defaults):

```ini
backend        = cohere-coreml                    # cohere-coreml (alias: cohere)
precision      = q8                               # q8 (2.0B default) | q4 (2.0B q4 / Nano q4)
lang           = auto                             # auto | comma-separated ISO 639-1 codes (14 langs)
# vocab        = ~/.config/ane-dictate/vocab.json # auto-discovered vocab.{json,txt} if present
hotkey         = true                             # true | false
# voice_commands = false                          # opt-in bilingual voice editing commands
max_minutes    = 0                                # auto-stop minutes; 0 = unlimited
```
CLI: `ane-dictate download|serve|doctor|start|stop|abort|status|reload-vocab|transcribe|--version` (`--help` for flags; `doctor --trace` dumps the daemon diagnostic ring, `download --allow-metered` permits cellular/Hotspot downloads, `serve --voice-commands` enables voice editing commands).

<details>
<summary><strong>Build from Source, Tests &amp; Offline Export</strong></summary>

```sh
cmake --preset default && cmake --build --preset default -j && ctest --preset default --output-on-failure
cmake --preset tsan && cmake --build --preset tsan -j && ctest --preset tsan -L unit --output-on-failure
uv run ane-weights cohere-pipeline --help
```
Requires Apple silicon macOS, Xcode CLT, and CMake ≥ 3.28 (zero external C++ dependencies, zero private ANE frameworks, zero MLX runtime dependency).
</details>

## License

Apache-2.0. Builds on the ANE hardware research of **José Ignacio Naranjo** ([`123-code/Apple-Neural-Engine`](https://github.com/123-code/Apple-Neural-Engine)) and **Spencer H. Bryngelson** ([`arXiv:2606.22283`](https://arxiv.org/abs/2606.22283)). Weights (`CohereLabs/cohere-transcribe-2.0` Apache-2.0) are downloaded separately under their respective licenses.
