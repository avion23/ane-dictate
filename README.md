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

`ane-dictate` runs local push-to-talk dictation on the Apple Neural Engine, typing words directly at your macOS cursor with zero GPU usage and without touching the clipboard. Pick **Cohere Transcribe 2.0** (`cohere-coreml`, 14 languages) for maximum accuracy, or **Parakeet TDT 0.6B v3** (`parakeet-coreml`, 25 European languages) for minimal latency and memory footprint.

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

Apple M4 Max ([`bench/latency.py`](bench/latency.py) warm medians on `short_en` `5.6 s` / `long_en` `17.9 s`; [`ane-weights eval quality --snr-sweep`](python/ane_weights/eval/quality.py) 67-clip SNR sweep, `1,301` reference words, `0` non-speech insertions):

| Backend | `short_en` (`5.6 s`) | `long_en` (`17.9 s`) | Warm Boot | Peak Footprint | 67-Clip SNR-Sweep OpenASR WER | GPU |
|---|---:|---:|---:|---:|---:|---|
| `cohere-coreml` `2.0B q8` | `64.85 ms` | `290.5 ms` | `192 ms` | `282 MB` | `4.46%` batch / `6.07%` live | `0%` |
| `cohere-coreml` `2.0B q4` | `99.3 ms` | `295.2 ms` | `194 ms` | `287 MB` | `5.07%` batch | `0%` |
| `cohere-coreml` `Nano q4` | `43.0 ms` | `132.4 ms` | `89 ms` | `178 MB` | `6.38%` batch | `0%` |
| `parakeet-coreml` `q4` *(default)* | `16.6–18.2 ms` | `52.1 ms` | `87–114 ms` | `164–174 MB` | — | `0%` |
| `parakeet-ane` `q8` *(raw MIL)* | `16.5 ms` | `57.1 ms` | `12.1–12.3 s` | `1.42 GB` | — | `0%` |
| `parakeet-mlx` `q8` | `15.9–20.3 ms` | `53.4 ms` | `0.29 s` | `1.26 GB` | — | Metal |
| `whistle` *(80M ANE)* | `17.1 ms` | `58.5 ms` | `17.8 s` | `245 MB` | — | `0%` |

`—` indicates backends not run on the 67-clip Cohere SNR-sweep suite; see [`docs/weight-optimization.md`](docs/weight-optimization.md) for Parakeet corpus and SNR-sweep WERs (`1.93%` OpenASR WER on `librispeech-clean`).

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

Dependencies flow strictly downward across three module layers:

- **Core & ANE primitives ([`src/core/`](src/core/README.md), [`src/ane/`](src/ane/README.md)):** Pure C++17 streaming FSM, wait-free audio rings, and portable binary16/`MILBlob` tensor I/O with zero upward framework dependencies.
- **ASR runtimes & macOS adapters ([`src/asr/`](src/asr/README.md), [`src/daemon/`](src/daemon/README.md)):** Single-owner `Transcriber` backends (`CoreML`, raw MIL, `MLX`, `Whistle`) and NEON INT8 decoders driven by a lock-free `kqueue` daemon, CoreAudio capture, `CGEventTap`, and HUD (`src/platform/` -> `src/cli/`).
- **Embeddable C FFI & invariants ([`src/ffi/dictate_ffi.h`](src/ffi/dictate_ffi.h), [`CODING_RULES.md`](CODING_RULES.md)):** Building with `ANE_DICTATE_COREML_ONLY=1` produces a pure C11/CoreML library for macOS and iOS host apps; mechanical layer rules and tooling docs live in [`CODING_RULES.md`](CODING_RULES.md), [`bench/`](bench/README.md), and [`python/ane_weights/`](python/ane_weights/README.md).

## Design & Trade-offs

- **Public CoreML ANE by default ([`docs/cohere-transcribe-architecture.md`](docs/cohere-transcribe-architecture.md)):** `CoreML.framework` (`MLComputeUnitsCPUAndNeuralEngine`) places the entire encoder on the ANE while `aned` keeps weights out of caller RSS (`164–287 MB` vs. `1.42 GB` for in-memory MIL).
- **Overflow-safe ANE numerics ([`docs/ane-hardware.md`](docs/ane-hardware.md)):** M2+ ANE MACs accumulate in 32-bit signed fixed point that latches sticky `±Inf` at half of FP16 max; peak-guarded norms, `tanh`-based activations, and selective `FP16`/`Q8`/`W4_LUT` tiering prevent saturation across stages.
- **SRAM-bounded chunking & overlap ([`docs/weight-optimization.md`](docs/weight-optimization.md)):** Fixed `T ∈ {32, 64, 112}` buckets keep attention maps inside on-chip SRAM without DRAM spills, while long-audio transcription cuts near quiet windows and merges speech seams via timestamped word LCS.
- **Lock-free streaming & P-core decoding:** `LiveStream` gates silent pauses to `0%` ANE duty cycle using append-only `LocalAgreement-2`, while autoregressive decoders run INT8 on P-core L2 NEON with zero mutexes across the audio and daemon paths.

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
