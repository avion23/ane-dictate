<div align="center">
<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/logo-dark.svg">
  <source media="(prefers-color-scheme: light)" srcset="assets/logo-light.svg">
  <img alt="ane-dictate — Native local live dictation for Apple silicon" src="assets/logo-light.svg" width="380">
</picture>

[![Release](https://img.shields.io/github/v/tag/avion23/ane-dictate?label=version&style=flat-square&color=111827&labelColor=26282E)](https://github.com/avion23/ane-dictate/tags) [![Platform](https://img.shields.io/badge/macOS-Apple%20silicon%20(arm64)-111827?style=flat-square&logo=apple&logoColor=white&labelColor=26282E)](#quickstart) [![Language](https://img.shields.io/badge/C%2B%2B17-ObjC%2B%2B-111827?style=flat-square&labelColor=26282E)](#architecture) [![Accelerators](https://img.shields.io/badge/ANE%20%2B%20Metal%20MLX-NEON%20SDOT-111827?style=flat-square&labelColor=26282E)](#benchmarks) [![License](https://img.shields.io/badge/license-Apache--2.0-111827?style=flat-square&labelColor=26282E)](LICENSE)

Press **F18** or **Ctrl+Cmd+D** in any macOS app, speak, and stream words at your cursor. **0% GPU by default · Local-only · Zero clipboard touch**

[Quickstart](#quickstart) · [Benchmarks](#benchmarks) · [Architecture](#architecture) · [Design](#design--trade-offs) · [ANE Hardware](docs/ane-hardware.md) · [Weight Optimization](docs/weight-optimization.md) · [Configuration](#configuration)

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/hud-preview-dark.svg">
  <source media="(prefers-color-scheme: light)" srcset="assets/hud-preview-light.svg">
  <img alt="ane-dictate floating Liquid Glass HUD preview" src="assets/hud-preview-light.svg" width="600">
</picture>
</div>

---

`ane-dictate` is a native C++17/ObjC++ macOS live-dictation daemon and CLI running **Cohere Transcribe 2.0** (`2.0B` 48-layer stage-chained CoreML ANE & `2.0-nano` 24-layer CoreML ANE, 14 languages) and **Parakeet TDT 0.6B v3** (25 European languages via `LanguageMask`), plus optional **MLX GPU** (`parakeet-mlx`) and **Whistle 80M ANE** (`whistle`). Encoder passes run at **0% Metal GPU** on the Apple Neural Engine (`cohere-coreml`, `parakeet-coreml`, or raw MIL `parakeet-ane`) paired with a NEON INT8 CPU decoder, streaming directly via `CGEventTap` without touching the clipboard.

## Quickstart

```sh
brew tap avion23/ane-dictate https://github.com/avion23/ane-dictate
brew install avion23/ane-dictate/ane-dictate
ane-dictate download                     # Parakeet CoreML Q4 (or --model cohere|cohere-q4|cohere-nano)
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

**Apple M4 Max** ([`bench/latency.py`](bench/latency.py) warm medians on `short_en` `5.6 s` / `long_en` `17.9 s`; [`ane-weights eval quality --snr-sweep`](python/ane_weights/eval/quality.py) 67-clip SNR sweep, `1,301` ref words, `0` non-speech insertions):

| Backend | `short_en` (`5.6 s`) | `long_en` (`17.9 s`) | Warm Boot | Peak Footprint | 67-Clip SNR-Sweep OpenASR WER | GPU |
|---|---:|---:|---:|---:|---:|---|
| **`cohere-coreml` `2.0B q8`** | **64.85 ms** | **290.5 ms** | **192 ms** | **282 MB** | **4.46%** batch / **6.07%** live | **0%** |
| **`cohere-coreml` `2.0B q4`** | **99.3 ms** | **295.2 ms** | **194 ms** | **287 MB** | **5.07%** batch | **0%** |
| **`cohere-coreml` `Nano q4`** | **43.0 ms** | **132.4 ms** | **89 ms** | **178 MB** | **6.38%** batch | **0%** |
| **`parakeet-coreml` `q4`** *(default)* | **16.6–18.2 ms** | **52.1 ms** | **87–114 ms** | **164–174 MB** | — | **0%** |
| **`parakeet-ane` `q8`** *(raw MIL)* | **16.5 ms** | **57.1 ms** | `12.1–12.3 s` | `1.42 GB` | — | **0%** |
| `parakeet-mlx` `q8` | `15.9–20.3 ms` | `53.4 ms` | `0.29 s` | `1.26 GB` | — | Metal |
| `whistle` *(80M ANE)* | `17.1 ms` | `58.5 ms` | `17.8 s` | `245 MB` | — | **0%** |

<details>
<summary><strong>Reproduce benchmarks</strong></summary>

```sh
python3 bench/latency.py --backend cohere-coreml --precision q8
python3 bench/latency.py --backend parakeet-coreml --precision q4 --json base.json
python3 bench/latency.py --backend parakeet-coreml --precision q4 --baseline base.json --max-regression-pct 10
uv run ane-weights eval quality --snr-sweep --model "$HOME/Library/Application Support/ane-dictate/cohere" --configs cohere-coreml:q8:batch cohere-coreml:q8:live
uv run ane-weights eval multilingual --backend parakeet-coreml --precision q4
```
</details>

## Architecture

```mermaid
flowchart LR
    CA["CoreAudio (16 kHz / 16 ms)"] --> LS["LiveStream (80 ms tick + VAD)"] --> ANE["CoreML/MIL ANE Encoder"] --> DEC["NEON Decoder (INT8)"] --> LA["LocalAgreement-2 Commit"] --> OUT["CGEventTap / HUD"]
```

Strict downward CMake DAG (`core -> ane -> asr -> {ffi, platform -> daemon -> cli}`, enforced by [`tests/python/test_coding_rules.py`](tests/python/test_coding_rules.py)):

| Path | Target(s) | Responsibility | External dependencies |
|---|---|---|---|
| `src/cli/` | `ane-dictate` | CLI parser, SHA-256 model downloader, composition root | Foundation, Network |
| `src/daemon/` | `dictate_daemon` | Unix socket protocol, `kqueue` reactor, `DaemonSessionFSM` | — |
| `src/platform/` | `dictate_platform` | CoreAudio capture, `CGEventTap` hotkeys/typing, Liquid Glass HUD | AppKit, AudioToolbox; no ML |
| `src/ffi/` | `dictate_ffi` | Pure C99/C11 Hourglass ABI (`dictate_ffi.h`) over `core/` + `asr/` | CoreML (via `asr/`) |
| `src/asr/` | `dictate_asr`, `dictate_cohere_*`, `dictate_parakeet_*`, `dictate_whistle`, `dictate_int8` | Transcriber factory, quiet-point chunking, Cohere/Parakeet/Whistle runtimes, NEON SDOT INT8 GEMV | CoreML, `ane-native`, MLX, Accelerate |
| `src/ane/` | `dictate_ane_io`, `dictate_ane_ir` | Portable binary16 & `SafetensorsFile` (`io`); MIL 1.3 IR & `MILBlob v2` (`ir`) | Accelerate (`ir` only) |
| `src/core/` | `dictate_core` | Domain types, WAV/VAD, config, wait-free `SpscQueue`, `LiveStream` FSM | C++17 stdlib only |

[`src/ffi/dictate_ffi.h`](src/ffi/dictate_ffi.h) with `ANE_DICTATE_COREML_ONLY=1` provides a C11/CoreML embeddable library for macOS/iOS callers with zero private `_ANE*` symbols. Guides: [`CODING_RULES.md`](CODING_RULES.md) · [`src/core/`](src/core/README.md) · [`src/ane/`](src/ane/README.md) · [`src/asr/`](src/asr/README.md) · [`src/daemon/`](src/daemon/README.md) · [`bench/`](bench/README.md) · [`python/ane_weights/`](python/ane_weights/README.md).

## Design & Trade-offs

- **CoreML ANE default vs. raw MIL vs. MLX ([`docs/cohere-transcribe-architecture.md`](docs/cohere-transcribe-architecture.md)):** Public `CoreML.framework` (`MLComputeUnitsCPUAndNeuralEngine`) places 100% of encoder ops on ANE (`2,126/2,126` Parakeet `q4`; `5,439/5,439` Cohere `2.0B`) while `aned` keeps weights out of caller RSS (`164–287 MB` vs. `1.42 GB` for in-memory MIL).
- **Fixed-point ANE numerics ([`docs/ane-hardware.md`](docs/ane-hardware.md)):** M2+ ANE accumulates products in a 32-bit signed fixed-point unit that latches sticky `±Inf` at `±32,768`; peak-guarded `LayerNorm`/`RMSNorm`, `tanh`-based activations, and selective `FP16`/`W4_LUT`/`Q8` tiering keep every stage overflow-free.
- **Bounded-bucket chunking & adaptive overlap ([`docs/weight-optimization.md`](docs/weight-optimization.md)):** Weight-shared `T ∈ {32, 64, 112}` buckets stay inside on-chip SRAM (avoiding the `T = 264` spill cliff), while `transcribe` cuts long audio at quiet `100 ms` windows near `8.8 s` with `1.0 s` speech overlap merged by timestamped word LCS.
- **Wait-free streaming & P-core L2 NEON decoders:** `LiveStream` gates pauses to `0%` ANE duty cycle (`-60 dBFS` VAD, append-only `LocalAgreement-2`) while autoregressive decoders run per-row INT8 (`vdotq_s32`) on P-cores with zero mutexes across the audio/daemon path.

## Configuration

Optional `~/.config/ane-dictate/config` (precedence: CLI > `ANE_DICTATE_*` env > config > defaults):

```ini
backend     = parakeet-coreml                  # auto: cohere-coreml (if installed) | parakeet-coreml | parakeet-ane | parakeet-mlx | whistle
precision   = q4                               # q4 (parakeet-coreml/mlx, cohere-q4/nano) | q8 (cohere 2.0B/parakeet-ane)
lang        = auto                             # auto | comma-separated ISO 639-1 codes
# vocab     = ~/.config/ane-dictate/vocab.json # auto-discovered vocab.{json,txt} if present
hotkey      = true                             # true | false
max_minutes = 0                                # auto-stop minutes; 0 = unlimited
```
CLI: `ane-dictate download|serve|doctor|start|stop|abort|status|reload-vocab|transcribe|--version` (`--help` for flags).

<details>
<summary><strong>Build from Source, Tests &amp; Offline Export</strong></summary>

```sh
cmake --preset default && cmake --build --preset default -j && ctest --preset default --output-on-failure
cmake --preset tsan && cmake --build --preset tsan -j && ctest --preset tsan -L unit --output-on-failure
uv run ane-weights cohere-pipeline --model "$HOME/Library/Application Support/ane-dictate/cohere" --buckets 112
uv run --python 3.12 --script export/parakeet_coreml.py --precision q4 --q4-policy hybrid --gptq
```
Requires Apple silicon macOS, Xcode CLT, CMake ≥ 3.28, and optional `brew install mlx` (`-DANE_DICTATE_MLX=OFF`). Pins [`paoloanzn/ane-native`](https://github.com/paoloanzn/ane-native) at `68e7e97` with [`patches/ane-native-v0.2.0.patch`](patches/ane-native-v0.2.0.patch).
</details>

## License

Apache-2.0. Builds on the ANE work of **José Ignacio Naranjo** ([`123-code/Apple-Neural-Engine`](https://github.com/123-code/Apple-Neural-Engine)), **Spencer H. Bryngelson** ([`arXiv:2606.22283`](https://arxiv.org/abs/2606.22283)), and **Paolo Anzini** ([`paoloanzn/ane-native`](https://github.com/paoloanzn/ane-native)). Weights (`CohereLabs/cohere-transcribe-2.0` Apache-2.0; `avion23/parakeet-tdt-0.6b-v3-ane` CC-BY-4.0 from `nvidia/parakeet-tdt-0.6b-v3`; `Cactus-Compute/whistle`) are downloaded separately under their respective licenses.
