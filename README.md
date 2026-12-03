<div align="center">

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/logo-dark.svg">
  <source media="(prefers-color-scheme: light)" srcset="assets/logo-light.svg">
  <img alt="ane-dictate — Native local live dictation for Apple silicon" src="assets/logo-light.svg" width="400">
</picture>

<br/>

[![Release](https://img.shields.io/github/v/tag/avion23/ane-dictate?label=version&style=flat-square&color=111827&labelColor=26282E)](https://github.com/avion23/ane-dictate/tags)
[![Platform](https://img.shields.io/badge/macOS-Apple%20silicon%20(arm64)-111827?style=flat-square&logo=apple&logoColor=white&labelColor=26282E)](#quickstart)
[![Language](https://img.shields.io/badge/C%2B%2B17%20%2F%20C%2B%2B20-ObjC%2B%2B-111827?style=flat-square&labelColor=26282E)](#architecture)
[![Accelerators](https://img.shields.io/badge/ANE%20%2B%20Metal%20MLX-NEON%20SDOT-111827?style=flat-square&labelColor=26282E)](#benchmarks)
[![License](https://img.shields.io/badge/license-Apache--2.0-111827?style=flat-square&labelColor=26282E)](LICENSE)

<p>
  Press <strong>F18</strong> or <strong>Ctrl+Cmd+D</strong> in any macOS app, speak, and watch words stream live at your cursor.<br/>
  <strong>0% GPU by default · No cloud · No Python at runtime · Zero clipboard touch</strong>
</p>

<p>
  <a href="#quickstart">Quickstart</a> ·
  <a href="#benchmarks">Benchmarks</a> ·
  <a href="#architecture">Architecture</a> ·
  <a href="#design--trade-offs">Design</a> ·
  <a href="#configuration">Configuration</a>
</p>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/hud-preview-dark.svg">
  <source media="(prefers-color-scheme: light)" srcset="assets/hud-preview-light.svg">
  <img alt="ane-dictate floating Liquid Glass HUD preview" src="assets/hud-preview-light.svg" width="640">
</picture>

</div>

---

Native C++ macOS live-dictation daemon (`~640 KB`) running **Parakeet TDT 0.6B v3** (25 European languages) directly on the **Apple Neural Engine** (`parakeet-ane`, default — **0% Metal GPU**, leaving your GPU free for local LLMs), with optional **MLX GPU** (`parakeet-mlx`) and **Whistle 80M ANE** (`whistle`) backends.

## Quickstart

```sh
brew tap avion23/ane-dictate https://github.com/avion23/ane-dictate
brew install avion23/ane-dictate/ane-dictate
ane-dictate download                     # fetches & SHA-256-verifies Parakeet TDT 0.6B v3 (2.5 GB)
brew services start ane-dictate
ane-dictate doctor
```

1. Allow `ane-dictate` in **System Settings → Privacy & Security → Accessibility** (`ane-dictate doctor` confirms when hotkeys attach).
2. Press **F18** or **Ctrl+Cmd+D** to toggle dictation; **Escape** cancels.
3. Optional — remap the MacBook dictation key to F18 (until reboot):
   ```sh
   python3 "$(brew --prefix)/share/ane-dictate/scripts/keymap.py" apply
   ```

<details>
<summary><strong>Keep Accessibility permission across Homebrew upgrades</strong></summary>

Sign the binary once with a local self-signed Code Signing certificate in Keychain Access so macOS TCC keys to the certificate instead of the versioned Cellar path:

```sh
codesign --force --sign "Your Cert" --identifier io.github.avion23.ane-dictate "$(brew --prefix)/opt/ane-dictate/bin/ane-dictate"
brew services restart ane-dictate
```

</details>

## Benchmarks

<div align="center">
<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/benchmarks-dark.svg">
  <source media="(prefers-color-scheme: light)" srcset="assets/benchmarks-light.svg">
  <img alt="Apple M4 Max end-to-end latency benchmark chart" src="assets/benchmarks-light.svg" width="760">
</picture>
</div>

Apple M4 Max (median of 10 warm runs, **100% token parity** with `parakeet-mlx`; Python `parakeet-mlx` takes 🔴 `99.1 ms` on `7.4 s`):

| Backend | `1.3 s` | `7.4 s` | `20.9 s` | Boot | Peak RAM | GPU |
|---|---:|---:|---:|---:|---:|---|
| **`parakeet-ane` `q8`** *(default)* | 🟢 **8.9 ms** | 🔵 **20.5 ms** | 🟡 **61.4 ms** | 🟡 9.1 s | 1.26 GB | 🟢 **0%** |
| `parakeet-ane` `fp16` | 🟢 12.9 ms | 🔵 20.7 ms | 🟡 62.7 ms | 🟡 10.7 s | 2.37 GB | 🟢 **0%** |
| `parakeet-mlx` `q8` | 🟢 9.7 ms | 🔵 20.3 ms | 🟡 53.4 ms | 🟢 0.29 s | 1.26 GB | Metal |
| `parakeet-mlx` `fp16` | 🟢 14.6 ms | 🔵 24.3 ms | 🟡 54.8 ms | 🟢 0.22 s | 1.87 GB | Metal |
| `whistle` *(7 langs)* | 🟢 6.8 ms | 🟢 17.1 ms | 🟡 58.5 ms | 🔴 17.8 s | 245 MB | 🟢 **0%** |

<details>
<summary><strong>Reproduce &amp; per-language breakdown (EN / DE / FR / room noise)</strong></summary>

```sh
python3 benchmarks/bench.py --backend parakeet-ane --precision q8
python3 benchmarks/bench.py --backend parakeet-mlx --precision q8
python3 benchmarks/bench.py --backend whistle
```

| Backend | `say_en` (7.4 s) | `say_de` (5.2 s) | `say_fr` (4.7 s) | Noise (-46 dBFS) |
|---|---:|---:|---:|---|
| **`parakeet-ane` `q8`** | **20.5 ms** (`12.8` ANE + `7.6` CPU) | **18.0 ms** (`12.8` ANE + `5.4` CPU) | **18.1 ms** (`12.8` ANE + `5.3` CPU) | Empty |
| `parakeet-ane` `fp16` | 20.7 ms (`13.3` ANE + `7.6` CPU) | 18.6 ms (`13.2` ANE + `5.4` CPU) | 18.6 ms (`13.3` ANE + `5.3` CPU) | Empty |
| `parakeet-mlx` `q8` | 20.3 ms (`16.8` GPU + `3.4` CPU) | 18.5 ms (`16.1` GPU + `2.4` CPU) | 15.9 ms (`12.8` GPU + `3.0` CPU) | Empty |
| `parakeet-mlx` `fp16` | 24.3 ms (`20.5` GPU + `3.5` CPU) | 22.8 ms (`19.9` GPU + `2.8` CPU) | 18.8 ms (`15.9` GPU + `2.9` CPU) | Empty |
| `whistle` | 17.1 ms (`3.0` ANE + `14.1` CPU) | 19.1 ms (`3.0` ANE + `16.1` CPU) | 16.7 ms (`3.0` ANE + `13.6` CPU) | `"Thank you."` |

</details>

## Architecture

<div align="center">
<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/dataflow-dark.svg">
  <source media="(prefers-color-scheme: light)" srcset="assets/dataflow-light.svg">
  <img alt="Live dictation 200 ms streaming data flow" src="assets/dataflow-light.svg" width="760">
</picture>
</div>

<br/>

<div align="center">
<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/architecture-dark.svg">
  <source media="(prefers-color-scheme: light)" srcset="assets/architecture-light.svg">
  <img alt="Enforced CMake static-library dependency DAG" src="assets/architecture-light.svg" width="760">
</picture>
</div>

## Design & Trade-offs

- **ANE default (`parakeet-ane`) vs MLX GPU (`parakeet-mlx`):** Compiles all 24 FastConformer layers + `joint.enc` directly from `model.safetensors` (`pread`, zero 2.5 GB mmap RSS) into one `~568 MiB` MILBlob v2 W8A16 INT8 (`constexpr_blockwise_shift_scale`) session with pre-folded `linear_pos`, folded BatchNorm/Macaron scales, and transpose-free `[1, H, D, T]` attention. Pays `9.1 s` once at daemon boot so live ticks run in `9–21 ms` at **0% GPU**; pass `--backend parakeet-mlx` for `0.3 s` cold one-shot CLI runs.
- **Two ANE buckets (`T=32`, `T=112`) + `8.8 s` chunking:** Shares one weight blob (`6.5 ms` / `12.8 ms`), covers the bounded `6 s` live window in one pass, and avoids the `T=264` ANE throughput cliff.
- **Rewritten ANE activations (`0.5·tanh(0.5·x)+0.5`):** Replaces native MIL SiLU/sigmoid whose ~0.015 error amplifies ~200× through BatchNorm-folded depthwise convs; overflow-proof in FP16 with 100% token parity.
- **CPU P-core L2 INT8 decoders (`src/asr/int8_gemv.cpp`):** Autoregressive decoding is tiny GEMVs where GPU sync dominates; per-row symmetric INT8 (`12–18 MB` in P-core L2) via NEON SDOT (`vdotq_s32`) + GCD cuts decode **3.6×** (Parakeet) and **1.8×** (Whistle).
- **Monotone LocalAgreement-2 + `CGEvent` Unicode typing:** Never sends synthetic Backspaces (safe in terminals/Vim) and never touches the clipboard; uncommitted words preview live in the Liquid Glass HUD and commit on 2-tick agreement or `450 ms` quiet. A `-40 dBFS` RMS gate blocks room-tone hallucinations with zero extra VAD model.

## Configuration

Optional `~/.config/ane-dictate/config` (precedence: CLI > `ANE_DICTATE_*` env > config > defaults; restart with `brew services restart ane-dictate`):

```ini
backend   = parakeet-ane   # parakeet-ane (default) | parakeet-mlx | whistle
precision = q8             # q8 (default) | fp16 | q4 (parakeet-mlx only)
lang      = auto           # auto | en | de | fr | es | it | nl | pl
hotkey    = true           # true | false
```

```sh
ane-dictate serve [--backend B] [--precision P] [--model DIR] [--socket PATH] [--lang LANG] [--no-hotkey]
ane-dictate download | doctor | start | stop | abort | status
ane-dictate transcribe [--backend B] [--precision P] CLIP.wav
```

Logs: `$(brew --prefix)/var/log/ane-dictate.log`.

<details>
<summary><strong>Unix Socket Protocol</strong></summary>

Line protocol on `$TMPDIR/ane-dictate.sock` (`0600`, same-UID via `getpeereid`), replying `OK [text]` or `ERR message`: `START`, `STOP [lang]`, `ABORT`, `STATUS`, `TRANSCRIBE /abs/path.wav [lang]`.

</details>

<details>
<summary><strong>Optional Whistle ANE Model Export</strong></summary>

```sh
uv run --script "$(brew --prefix)/share/ane-dictate/scripts/export.py" --download \
  --out "$HOME/Library/Application Support/ane-dictate/model"
ane-dictate serve --backend whistle
```

</details>

<details>
<summary><strong>Build from Source, Tests &amp; Upstream <code>ane-native</code></strong></summary>

Requires Apple silicon macOS, Xcode CLT, CMake ≥ 3.28, and optional `brew install mlx` (`-DANE_DICTATE_MLX=OFF` builds without MLX while keeping `parakeet-ane` default):

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release && cmake --build build -j
ctest --test-dir build --output-on-failure
```

Pins [avion23/ane-native](https://github.com/avion23/ane-native) at `68426f1` (`ane-dictate-sdk`: upstream `paoloanzn/ane-native` + stale-stage recovery, `4 GiB − 1 B` weight cap, MILBlob v2 dtypes 1–17, per-file descriptors). Pass `-DANE_NATIVE_SOURCE_DIR=/path/to/ane-native` for offline builds.

</details>

## License

Apache-2.0. Model weights (`mlx-community/parakeet-tdt-0.6b-v3`, `Cactus-Compute/whistle`) are downloaded separately under their respective licenses.
