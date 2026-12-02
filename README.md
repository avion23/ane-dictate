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
[![Accelerators](https://img.shields.io/badge/Metal%20MLX%20%2B%20ANE-NEON%20SDOT-111827?style=flat-square&labelColor=26282E)](#benchmarks)
[![License](https://img.shields.io/badge/license-Apache--2.0-111827?style=flat-square&labelColor=26282E)](LICENSE)

<p>
  Press <strong>F18</strong> or <strong>Ctrl+Cmd+D</strong> in any macOS app, speak, and watch words stream live at your cursor.<br/>
  <strong>No cloud · No Python at runtime · No Electron · Zero clipboard touch</strong>
</p>

<p>
  <a href="#quickstart">Quickstart</a> ·
  <a href="#benchmarks">Benchmarks</a> ·
  <a href="#how-it-works">How It Works</a> ·
  <a href="#architecture">Architecture</a> ·
  <a href="#engineering-trade-offs">Trade-offs</a> ·
  <a href="#configuration">Configuration</a> ·
  <a href="#contributing">Contributing</a>
</p>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/hud-preview-dark.svg">
  <source media="(prefers-color-scheme: light)" srcset="assets/hud-preview-light.svg">
  <img alt="ane-dictate floating Liquid Glass HUD preview" src="assets/hud-preview-light.svg" width="640">
</picture>

</div>

---

On an Apple M4 Max, the default backend (**Parakeet TDT 0.6B v3**, 25 European languages) transcribes a 7.4 s utterance in **21 ms** (**4.6× faster than Python `parakeet-mlx`**) with **~0.3 s cold start** and **~120–156 MB RSS**. A second built-in backend (**Whistle 80M**) runs a custom MIL 1.3 / MILBlob v2 compiler directly on the **Apple Neural Engine** (`17.2 ms` total on 7.4 s).

## Highlights

- **Single ~515 KB native daemon** — stays warm in the background (`brew services`), zero Python/Node/Electron overhead.
- **Zero clipboard pollution** — injects committed UTF-8 text via `CGEventKeyboardSetUnicodeString` (preserving surrogate pairs and combining marks), never touching Raycast/Alfred/CopyClip history.
- **Live LocalAgreement-2 streaming** — re-transcribes every 200 ms, bounds continuous-speech windows to ~2 s of committed context via TDT token timestamps (flat ~12–20 ms ticks even over 5-minute monologues), and auto-commits the final word after a 450 ms speech pause.
- **Native Liquid Glass telemetry HUD** — non-activating `NSPanel` (`NSGlassEffectView` on macOS 26+, frosted `NSVisualEffectView` + specular rim on macOS 13–15) with a live 20 Hz 5-bar mic waveform calibrated to the `-40 dBFS` speech gate, logit-softmax confidence dot, tabular tick latency (`14 ms`), and backend tag (`MLX`/`ANE`).
- **Crash-safe & scriptable** — line-oriented Unix domain socket (`START`, `STOP`, `ABORT`, `STATUS`, `TRANSCRIBE`) with `O_EXLOCK` lockfiles, `getpeereid` same-UID auth, and `kqueue` signal handling.

## Quickstart

```sh
brew tap avion23/ane-dictate https://github.com/avion23/ane-dictate
brew install avion23/ane-dictate/ane-dictate
ane-dictate download                     # fetches & SHA-256-verifies Parakeet TDT 0.6B v3 (2.5 GB)
brew services start ane-dictate
ane-dictate doctor                       # checks model, daemon, and Accessibility permission
```

1. Allow `ane-dictate` in **System Settings → Privacy & Security → Accessibility** (`ane-dictate doctor` reports when the daemon has attached hotkeys).
2. Press **F18** or **Ctrl+Cmd+D** to start/stop live dictation; press **Escape** to cancel. macOS prompts for microphone access on your first recording.
3. Optional — remap the MacBook dictation key to F18 (until reboot):
   ```sh
   python3 "$(brew --prefix)/share/ane-dictate/scripts/keymap.py" apply
   ```

> [!TIP]
> **Preserving Accessibility across Homebrew upgrades:** macOS TCC keys ad-hoc binaries to their versioned Cellar path. To keep one Accessibility entry permanently across upgrades, sign with a self-signed Code Signing certificate in Keychain Access:
> ```sh
> codesign --force --sign "Your Cert" --identifier io.github.avion23.ane-dictate "$(brew --prefix)/opt/ane-dictate/bin/ane-dictate"
> brew services restart ane-dictate
> ```

## Benchmarks

<div align="center">
<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/benchmarks-dark.svg">
  <source media="(prefers-color-scheme: light)" srcset="assets/benchmarks-light.svg">
  <img alt="Apple M4 Max end-to-end latency benchmark chart" src="assets/benchmarks-light.svg" width="760">
</picture>
</div>

Reproduce on your own Mac (synthesizes deterministic speech + room-noise clips via macOS `say` / `afconvert`, zero binary audio assets in git):

```sh
python3 benchmarks/bench.py --backend parakeet --precision q8
python3 benchmarks/bench.py --backend whistle
```

### Shipped Backends (End-to-End Wall Time, Warm Median on Apple M4 Max)

Measured on an Apple M4 Max (12 P-cores, 16 MB L2, 546 GB/s unified memory) with **100% exact token parity** against `parakeet-mlx` across English, German, French, and 21 s clips (🟢 `< 20 ms` · 🔵 `20–30 ms` · 🟡 `30–65 ms` · 🔴 `> 80 ms`):

| Clip | Python `parakeet-mlx` (FP32) | `ane-dictate` Parakeet `q8` (MLX GPU + CPU INT8) | `ane-dictate` Parakeet `fp16` (MLX GPU + CPU INT8) | `ane-dictate` Whistle (ANE + CPU INT8) |
|---|---:|---:|---:|---:|
| `0.5 s` | — | 🟢 **6.0 ms** (`5.3` GPU + `0.6` CPU) | — | — |
| `2.0 s` | — | 🟢 **10.0 ms** (`9.3` GPU + `0.7` CPU) | — | — |
| `7.4 s` (`say_en`) | 🔴 99.1 ms | 🔵 **21.3 ms** (`17.3` GPU + `3.9` CPU) | 🔵 26.2 ms (`22.3` GPU + `3.9` CPU) | 🟢 **17.2 ms** (`3.2` ANE + `13.8` CPU) |
| `say_de` (~5.3 s) | — | 🟢 **19.5 ms** (`16.9` GPU + `2.6` CPU) | 🔵 24.5 ms (`21.9` GPU + `2.6` CPU) | 🟢 **19.0 ms** (`3.0` ANE + `15.8` CPU) |
| `say_fr` (~4.7 s) | — | 🟢 **16.5 ms** (`13.6` GPU + `2.9` CPU) | 🔵 20.0 ms (`17.1` GPU + `2.9` CPU) | 🟢 **16.6 ms** (`3.0` ANE + `13.4` CPU) |
| `20.9 s` (`long_en`) | — | 🟡 **56.8 ms** (`44.8` GPU + `12.1` CPU) | 🟡 59.2 ms (`47.1` GPU + `12.1` CPU) | 🟡 **58.7 ms** (`10.6` ANE + `47.2` CPU) |
| **Cold load (daemon boot)** | 🟡 ~1.6 s | 🟢 **~0.3–0.4 s** | 🟢 **~0.3–0.4 s** | 🔴 ~19 s (once at boot) |
| **Resident RAM (RSS)** | — | 🟢 **120–156 MB** | 🔵 ~240 MB | 🟢 ~140 MB |
| **Languages** | 25 European | 25 European (auto) | 25 European (auto) | 7 (EN/DE/FR/ES/IT/NL/PL) |

*Quantizing Whistle's CPU decoder to per-row INT8 NEON SDOT + `vvexpf` softmax cut its decode time **1.8×** (`24.6 → 13.8 ms` on `say_en`, `84.5 → 47.2 ms` on `long_en`).*

### Real Parakeet TDT 0.6B v3 Weights: M4 Max ANE vs MLX Metal GPU

We also compiled all 24 real FastConformer layers of Parakeet TDT 0.6B v3 directly onto the M4 Max ANE in **one single session** (after empirically probing `_ANEInMemoryModel` up to its `4 GiB − 1 B` ceiling and upstreaming fixes to `paoloanzn/ane-native`):

| Encoder Variant (Real Weights) | Weights | Cold Compile (once at boot) | `say_en` (`T=93`) | `say_de` (`T=66`) | `say_fr` (`T=59`) | `long_en` (`T=262`) | Rel L2 vs FP32 | Tokens vs FP32 |
|---|---:|---|---:|---:|---:|---:|---:|---|
| ANE FP16 (24 layers only, padded `T=96/264`) | 1153 MiB | 🟡 5.1 s / 10.0 s | 🟢 13.0 ms | 🟢 13.0 ms | 🟢 13.0 ms | 🟡 60.4 ms | 🟡 2.15–6.22% | 🟢 **100% identical** |
| **ANE W8A16 INT8** (`constexpr_affine_dequantize`) | **578 MiB** | 🟡 4.6 s / 8.3 s | 🟢 **12.4 ms** | 🟢 **12.3 ms** | 🟢 **12.1 ms** | 🟡 **53.7 ms** | 🟡 2.96–9.79% | 🟢 **100% identical** |
| MLX GPU `fp16` (full encoder incl. mel + subsampling) | ~1200 MiB | 🟢 **0.27 s** | 🔵 22.3 ms | 🔵 21.9 ms | 🟢 17.1 ms | 🟡 **47.1 ms** | 🟢 **0.16–0.90%** | 🟢 **100% identical** |
| **MLX GPU `q8`** (full encoder, shipped default) | **~600 MiB** | 🟢 **0.26 s** | 🟢 18.0 ms | 🟢 16.9 ms | 🟢 13.6 ms | 🟡 50.2 ms | — | 🟢 **100% identical** |

## How It Works

1. **Apple Neural Engine (Whistle encoder + Parakeet ANE study):** Executes MIL 1.3 / MILBlob v2 graphs at ~120 GB/s of weight bandwidth (`3.0 ms` for Whistle's 80M encoder; `5.1 ms` at `T=7` and `12.1–12.4 ms` at `T=96` for 24-layer Parakeet W8A16 INT8). On M4 Max, ANE INT8 weights stay compressed as real `int8` bytes and dequantize on the fly into FP16 MACs (`2.0×` speedup for `T ≤ 64`, 5–10% at `T ≥ 88`, 50% smaller weights). For Parakeet 0.6B, adding ~2–4 ms for mel + 8× subsampling makes ANE roughly tie MLX `q8` at 7 s and trail at 21 s (`53.7+ ms` vs `50.2 ms`), while paying 4.6–10 s compile per static bucket and larger activation drift from ANE's approximate SiLU/sigmoid/softmax (reducible to `0.87–1.63%` FP16 / `2.4–3.7%` INT8 by rewriting SiLU as `x·(0.5·tanh(x/2)+0.5)` and sigmoid as `1/(1+exp(-x))`).
2. **Metal GPU via MLX (Parakeet encoder, default):** Fused QKV projections, precomputed pre-scaled sinusoidal relative positions, folded `0.5×` Macaron residual scales, BatchNorm-folded depthwise convolutions, and `mlx::core::compile(..., shapeless=true)` reach **7.6–9.5 TFLOPS** (82–92% of MLX GEMM roof) with **dynamic sequence lengths**, **0.3 s cold load**, and **0.16–0.90% rel L2**.
3. **CPU P-Core L2 NEON SDOT (both decoders):** Autoregressive decoding (Parakeet TDT `[8198×640]` + 2-layer LSTM; Whistle 8-layer Kronecker-MLP + Engram + `[8199×512]` LM head) is latency-bound small GEMV where GPU per-step sync overhead hurts. Quantizing projections to **per-row symmetric INT8** shrinks working sets to **~12–18 MB** (fitting inside one 16 MB P-core L2 cache) and runs via shared ARMv8.2 NEON SDOT (`vdotq_s32`) + interactive GCD P-core lanes (`src/asr/int8_gemv.cpp`) — cutting Parakeet decode **3.6×** (`12.8 → 3.5 ms`) and Whistle decode **1.8×** (`24.6 → 13.8 ms`).

## Architecture

### Live Dictation Data Flow

```mermaid
flowchart LR
    Mic["Mic (16 kHz PCM16)"] --> AQ["AudioQueue (40 ms buf)"]
    AQ -- "20 Hz RMS" --> HUD["Liquid Glass HUD"]
    AQ -- "200 ms tick" --> VAD{"-40 dBFS Gate"}
    VAD -- "quiet" --> HUD
    VAD -- "speech" --> Enc["Encoder (MLX GPU / ANE)"]
    Enc --> Dec["Decoder (CPU INT8 SDOT)"]
    Dec --> LA["LocalAgreement-2"]
    LA -- "pending tail + conf" --> HUD
    LA -- "committed words" --> Key["CGEvent Unicode Typing"]
```

### Enforced Module Dependency DAG

Every module is a separate CMake static library in [CMakeLists.txt](CMakeLists.txt) — `dictate_core` has zero macOS, GPU, ANE, or audio-hardware dependencies, and all 5 unit-test targets link only the module they verify:

```mermaid
flowchart TD
    CLI["cli (main, SHA-256 download)"] --> Daemon["daemon (AF_UNIX IPC, kqueue, live FSM)"]
    Daemon --> Platform["platform (AudioQueue, CGEventTap, Liquid Glass HUD)"]
    Daemon --> ASR["asr (Transcriber facade, 30 s chunker)"]
    ASR --> Whistle["asr/whistle (ANE MIL 1.3 + CPU INT8)"]
    ASR --> Parakeet["asr/parakeet (MLX GPU + CPU INT8, C++20)"]
    Whistle --> INT8["asr/int8_gemv (NEON vdotq_s32 + GCD)"]
    Parakeet --> INT8
    Platform --> Core["core (types, WAV/VAD, LocalAgreement-2, config — stdlib only)"]
    ASR --> Core
    Daemon --> Core
```

## Engineering Trade-offs

| Decision | What We Chose | What We Gave Up | Why |
|---|---|---|---|
| **Parakeet encoder: MLX GPU vs ANE** | Metal GPU (`q8`) default; Whistle ANE optional | Zero-GPU Parakeet execution | Real-weight M4 Max probes showed ANE W8A16 ties MLX `q8` at 7 s (`~15–16 ms` incl. subsampling) and loses at 21 s (`53.7+ ms` vs `50.2 ms`), while adding 4.6–10 s compile per static bucket and 3–10% activation drift vs MLX's 0.3 s cold start and 0.16–0.90% rel L2. |
| **Decoders: CPU INT8 NEON SDOT vs GPU** | Per-row symmetric INT8 on P-core L2 (`12–18 MB`) | FP32 decoder weights | Greedy TDT/autoregressive steps are tiny GEMVs where Metal command-buffer sync dominates. Keeping weights inside one 16 MB P-core L2 cuts Parakeet decode **3.6×** and Whistle **1.8×** with 100% token parity on Parakeet. |
| **Streaming edits: LocalAgreement-2 vs retraction** | Monotone commit (never sends synthetic Backspaces) | Instant emission of the very last unfinished word | Synthetic Backspaces corrupt terminals, Vim modes, and undo stacks. Holding the tail for 2 ticks (or 450 ms pause) while showing uncommitted words immediately in the HUD avoids every retraction hazard. |
| **Text injection: `CGEvent` Unicode vs clipboard** | `CGEventKeyboardSetUnicodeString` | Zero-permission paste shortcuts | Never touches or clobbers system pasteboard / Raycast / Alfred / CopyClip history, while preserving UTF-16 surrogate pairs and combining marks. |
| **Silence gating: `-40 dBFS` energy floor vs neural VAD** | Deterministic 100 ms max-frame RMS gate | Speech-vs-music classification | Zero extra model/RAM/latency; prevents per-utterance mel normalization from amplifying `-55..-45 dBFS` room tone into `"Mm-hmm."` / `"Yeah."` hallucinations. |
| **Distribution: Homebrew Mach-O vs notarized `.app`** | Single ~515 KB Homebrew CLI + `brew services` | Automatic TCC persistence across upgrades | Avoids a paid Apple Developer ID notarization pipeline and installs from source in 7 s; users who want persistent Accessibility across upgrades can self-sign once with a local Keychain cert. |

## Configuration

Configure the background service persistently (survives `brew upgrade`) in `~/.config/ane-dictate/config` (or `$XDG_CONFIG_HOME/ane-dictate/config`, `$ANE_DICTATE_CONFIG`):

```ini
# Precedence: CLI flags > environment variables > config file > defaults
backend   = parakeet   # parakeet | whistle
precision = q8         # q8 | fp16 | q4 (parakeet only)
lang      = auto       # auto | en | de | fr | es | it | nl | pl
hotkey    = true       # true | false
# model   = ~/Library/Application Support/ane-dictate/parakeet
# socket  = ~/run/ane-dictate.sock
```

Apply changes with `brew services restart ane-dictate` and verify with `ane-dictate doctor`.

### CLI Usage

```sh
ane-dictate serve [--backend parakeet|whistle] [--precision q8|fp16|q4]
                  [--model DIR] [--socket PATH] [--lang auto|en|de|fr|es|it|nl|pl] [--no-hotkey]
ane-dictate download [--model DIR]                # download & SHA-256-verify Parakeet TDT 0.6B v3
ane-dictate doctor [--socket PATH]                # inspect config, models, daemon, and Accessibility
ane-dictate start | abort | status                # control daemon over Unix socket
ane-dictate stop [--lang LANG]                    # stop recording and print transcript to stdout
ane-dictate transcribe [--backend ...] CLIP.wav   # mono 16 kHz PCM16 or float32 WAV
ane-dictate --version
```

Environment variables: `ANE_DICTATE_BACKEND`, `ANE_DICTATE_PRECISION`, `ANE_DICTATE_MODEL`, `ANE_DICTATE_SOCKET`, `ANE_DICTATE_CONFIG`.

<details>
<summary><strong>Unix Socket Protocol</strong></summary>

One line per connection on `$TMPDIR/ane-dictate.sock` (mode `0600`, peer UID verified via `getpeereid`), replying `OK [text]` or `ERR message`:

```text
START
STOP [lang]
ABORT
STATUS
TRANSCRIBE /absolute/path.wav [lang]
```

</details>

<details>
<summary><strong>Optional Whistle ANE Backend</strong></summary>

```sh
uv run --script "$(brew --prefix)/share/ane-dictate/scripts/export.py" --download \
  --out "$HOME/Library/Application Support/ane-dictate/model"
ane-dictate serve --backend whistle
```

</details>

<details>
<summary><strong>Building from Source &amp; Upstream <code>ane-native</code></strong></summary>

Requires macOS on Apple silicon (`arm64`), Xcode Command Line Tools, CMake ≥ 3.28, and `brew install mlx` (pass `-DANE_DICTATE_MLX=OFF` to build Whistle-only without MLX):

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j
ctest --test-dir build --output-on-failure
```

`CMakeLists.txt` currently fetches [avion23/ane-native](https://github.com/avion23/ane-native) at commit `bbca4b4` (forked from [paoloanzn/ane-native](https://github.com/paoloanzn/ane-native) with `O_EXLOCK` stale staging-directory recovery). Upstream contributions to `paoloanzn/ane-native`: [PR #3](https://github.com/paoloanzn/ane-native/pull/3) (1×1 transfer fast path, **merged**), [PR #1](https://github.com/paoloanzn/ane-native/pull/1) (stale-stage recovery), [PR #2](https://github.com/paoloanzn/ane-native/pull/2) (session lifetime), [PR #13](https://github.com/paoloanzn/ane-native/pull/13) (`4 GiB − 1 B` weight cap), [PR #14](https://github.com/paoloanzn/ane-native/pull/14) (MILBlob v2 dtypes 1–17), and [PR #15](https://github.com/paoloanzn/ane-native/pull/15) (multi-file descriptor hashing). Pass `-DANE_NATIVE_SOURCE_DIR=/path/to/ane-native` to build offline.

</details>

## Contributing

Issues and pull requests are welcome. Before opening a PR, please run all 5 test targets cleanly with `-Wall -Wextra -Wpedantic`:

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release && cmake --build build -j
ctest --test-dir build --output-on-failure
```

> [!NOTE]
> - **macOS Apple silicon only:** relies on Metal/MLX, Apple Neural Engine, CoreAudio, CoreGraphics, and AppKit.
> - **No text retraction:** LocalAgreement-2 never sends synthetic Backspaces into your active document, so words are held until two ticks agree (or 450 ms of trailing quiet / stop). Uncommitted words appear immediately in the floating HUD.
> - **Daemon logs:** `$(brew --prefix)/var/log/ane-dictate.log`.

## License

Apache-2.0. Speech model weights (`mlx-community/parakeet-tdt-0.6b-v3` and `Cactus-Compute/whistle`) are downloaded separately under their respective licenses.
