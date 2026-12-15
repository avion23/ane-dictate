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

`ane-dictate` runs local push-to-talk dictation on the Apple Neural Engine, typing words directly at your macOS cursor with zero GPU usage and without touching the clipboard. Powered by **Cohere Transcribe 2.0** (`cohere-coreml`, `2.0B`, 14 languages) on public `CoreML.framework` ANE + a NEON INT8 CPU decoder.

## Quickstart

```sh
brew tap avion23/ane-dictate https://github.com/avion23/ane-dictate
brew install avion23/ane-dictate/ane-dictate
ane-dictate download                     # Cohere Transcribe 2.0 Q8 (or --model cohere-q4)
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

<div align="center">
<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/perf-latency-dark.svg">
  <source media="(prefers-color-scheme: light)" srcset="assets/perf-latency-light.svg">
  <img alt="Apple Silicon latency and ANE CPU overlap benchmark" src="assets/perf-latency-light.svg" width="840">
</picture>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/perf-accuracy-dark.svg">
  <source media="(prefers-color-scheme: light)" srcset="assets/perf-accuracy-light.svg">
  <img alt="Noise robustness SNR sweep and non-speech hallucination repair benchmark" src="assets/perf-accuracy-light.svg" width="840">
</picture>
</div>

Measured on Apple M4 Max with weight-repaired `v2` bundles (`100%` ANE encoder placement, zero GPU, zero non-speech insertions; see [`bench/README.md`](bench/README.md) and [`docs/cohere-transcribe-architecture.md`](docs/cohere-transcribe-architecture.md) for full tables and statistical gates):

| Preset | Speed (`5.6 s` / `17.9 s`) | Warm Boot | Peak RAM | 6-Lang OpenASR WER (`N = 11,949`) | GPU |
|---|---:|---:|---:|---:|---:|
| **`cohere-coreml` `q8`** *(default)* | **`47 ms`** / **`132 ms`** | `234 ms` | `73 MB` | **`4.8%`** | `0%` |
| **`cohere-coreml` `q4`** *(compact / iOS)* | **`46 ms`** / **`134 ms`** | `245 ms` | `73 MB` | **`4.8%`** | `0%` |

<details>
<summary><strong>Full metrics (3-WER breakdown, CIs) &amp; reproduce commands</strong></summary>

- **`eval_quality_v1 --snr-sweep` (`N = 1,301`):** `q8` `4.30%` OpenASR & norm WER (`5.76%` raw, `118×` RTFx); `q4` `5.00%` OpenASR & norm WER (`6.46%` raw, `115×` RTFx).
- **`locked_strat600` (`6` languages, `N = 11,949` OpenASR):** `q8` `4.81%` OpenASR (`4.95%` norm, `5.05%` raw); `q4` `4.83%` OpenASR (`4.98%` norm, `5.11%` raw); paired-bootstrap 95% BCa `[-0.18, +0.16] pp`.
- **Weight-space hallucination repair (`L5–L7 ffn.down_proj`):** `-91.7%` across `1,008` non-speech stress evals (`72 -> 6`; held-out clean modes `12 -> 0`, `-100%`) at `0.0%` WER delta (`95% CI [0.0, 0.0]`, `N = 1,301`).

```sh
python3 bench/latency.py --backend cohere-coreml --precision q8
python3 bench/latency.py --backend cohere-coreml --precision q8 --json base.json --baseline base.json --max-regression-pct 10
uv run ane-weights eval quality --snr-sweep --model "$HOME/Library/Application Support/ane-dictate/cohere" --configs cohere-coreml:q8:batch cohere-coreml:q8:live
```
</details>

## Architecture

<div align="center">
<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/architecture-dark.svg">
  <source media="(prefers-color-scheme: light)" srcset="assets/architecture-light.svg">
  <img alt="ane-dictate zero-GPU Apple Silicon runtime and weight pipeline architecture" src="assets/architecture-light.svg" width="840">
</picture>
</div>

Dependencies flow strictly downward across isolated modules ([`CODING_RULES.md`](CODING_RULES.md)):

- **Core & ANE primitives ([`src/core/`](src/core/README.md), [`src/ane/`](src/ane/README.md)):** Pure C++17 streaming FSM, wait-free audio rings, and portable binary16/`SafetensorsFile` I/O with zero locks and zero private ANE symbols.
- **ASR runtime & macOS daemon ([`src/asr/`](src/asr/README.md), [`src/daemon/`](src/daemon/README.md)):** Single-owner `cohere-coreml` runtime placing the full encoder on public `CoreML.framework` ANE (`aned` keeps weights out of caller RSS), overlapping `ANE || CPU` chunks on long audio, and injecting text directly via verified `AXUIElement` edits.
- **Portable FFI & offline weight pipeline ([`src/ffi/dictate_ffi.h`](src/ffi/dictate_ffi.h), [`python/ane_weights/`](python/ane_weights/README.md)):** Shared C11 CoreML FFI for macOS and iOS, plus overflow-safe ANE export ([`docs/ane-hardware.md`](docs/ane-hardware.md), [`docs/cohere-transcribe-architecture.md`](docs/cohere-transcribe-architecture.md)) and model-agnostic Jacobian Lens / weight-space repair ([`docs/weight-optimization.md`](docs/weight-optimization.md)).

## Configuration

Optional `~/.config/ane-dictate/config` (precedence: CLI > `ANE_DICTATE_*` env > config > defaults):

```ini
backend        = cohere-coreml                    # cohere-coreml (alias: cohere)
precision      = q8                               # q8 (2.0B default) | q4 (2.0B q4)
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
uv run ane-weights cohere-trace --help
```
Requires Apple silicon macOS, Xcode CLT, and CMake ≥ 3.28 (zero external C++ dependencies, zero private ANE frameworks, zero MLX runtime dependency).
</details>

## License

Apache-2.0. Builds on the ANE hardware research of **José Ignacio Naranjo** ([`123-code/Apple-Neural-Engine`](https://github.com/123-code/Apple-Neural-Engine)) and **Spencer H. Bryngelson** ([`arXiv:2606.22283`](https://arxiv.org/abs/2606.22283)). Weights (`CohereLabs/cohere-transcribe-2.0` Apache-2.0) are downloaded separately under their respective licenses.
