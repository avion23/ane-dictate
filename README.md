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
  <strong>0% GPU by default · No cloud · No Python at runtime · No Electron · Zero clipboard touch</strong>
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

On an Apple M4 Max, the default backend (**`parakeet-ane`** — NVIDIA **Parakeet TDT 0.6B v3**, 25 European languages) runs all 24 FastConformer layers + `joint.enc` in **W8A16 INT8** directly on the **Apple Neural Engine** with **0% Metal GPU usage**, leaving your GPU completely free for local LLMs while transcribing a 1.3 s clip in **8.9 ms** and a 7.4 s utterance in **20.5 ms** (**4.8× faster than Python `parakeet-mlx`**) with **100% exact token parity**. Two additional backends are built in: **`parakeet-mlx`** (Metal GPU via MLX, ~0.3 s cold load, `q8`/`fp16`/`q4`) and **`whistle`** (Whistle 80M on ANE, 245 MB footprint).

## Highlights

- **0% GPU by default (`parakeet-ane`)** — compiles all 24 real Parakeet FastConformer layers (`578 MiB` W8A16 INT8) into one multi-bucket ANE session (`T=32` / `T=112`) directly from `model.safetensors`, keeping Metal completely idle for local LLMs.
- **Single native daemon** — stays warm in the background (`brew services`), zero Python/Node/Electron overhead. The ~9 s ANE compile runs **once** at daemon boot; every live dictation tick runs in **9–21 ms**.
- **Zero clipboard pollution** — injects committed UTF-8 text via `CGEventKeyboardSetUnicodeString` (preserving surrogate pairs and combining marks), never touching Raycast/Alfred/CopyClip history.
- **Live LocalAgreement-2 streaming** — re-transcribes every 200 ms, bounds continuous-speech windows to ~2 s of committed context via TDT token timestamps (flat ~9–20 ms ticks even over 5-minute monologues), and auto-commits the final word after a 450 ms speech pause.
- **Native Liquid Glass telemetry HUD** — non-activating `NSPanel` (`NSGlassEffectView` on macOS 26+, frosted `NSVisualEffectView` + specular rim on macOS 13–15) with a live 20 Hz 5-bar mic waveform calibrated to the `-40 dBFS` speech gate, logit-softmax confidence dot, tabular tick latency (`14 ms`), and backend tag (`ANE`/`MLX`).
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
python3 benchmarks/bench.py --backend parakeet-ane --precision q8
python3 benchmarks/bench.py --backend parakeet-mlx --precision q8
python3 benchmarks/bench.py --backend whistle
```

### Shipped Backends (End-to-End Wall Time, Warm Median on Apple M4 Max)

Measured on an Apple M4 Max (12 P-cores, 16 MB L2, 546 GB/s unified memory), median of 10 warm runs per clip, with **100% exact token parity** between `parakeet-ane`, `parakeet-mlx`, and Python `parakeet-mlx` across English, German, French, and 21 s clips (🟢 `< 20 ms` · 🔵 `20–30 ms` · 🟡 `30–65 ms` · 🔴 `> 80 ms`):

| Clip | `parakeet-ane` `q8` (**default**, ANE + CPU) | `parakeet-ane` `fp16` (ANE + CPU) | `parakeet-mlx` `q8` (MLX GPU + CPU) | `parakeet-mlx` `fp16` (MLX GPU + CPU) | `whistle` (ANE + CPU INT8) | Python `parakeet-mlx` |
|---|---:|---:|---:|---:|---:|---:|
| `short_2s` (1.3 s) | 🟢 **8.9 ms** (`6.5` ANE + `2.5` CPU) | 🟢 **12.9 ms** (`10.4` ANE + `2.5` CPU) | 🟢 **9.7 ms** (`8.7` GPU + `0.9` CPU) | 🟢 14.6 ms (`13.5` GPU + `0.9` CPU) | 🟢 **6.8 ms** (`3.0` ANE + `3.8` CPU) | — |
| `say_en` (7.4 s) | 🔵 **20.5 ms** (`12.8` ANE + `7.6` CPU) | 🔵 **20.7 ms** (`13.3` ANE + `7.6` CPU) | 🔵 **20.3 ms** (`16.8` GPU + `3.4` CPU) | 🔵 24.3 ms (`20.5` GPU + `3.5` CPU) | 🟢 **17.1 ms** (`3.0` ANE + `14.1` CPU) | 🔴 99.1 ms |
| `say_de` (5.2 s) | 🟢 **18.0 ms** (`12.8` ANE + `5.4` CPU) | 🟢 **18.6 ms** (`13.2` ANE + `5.4` CPU) | 🟢 **18.5 ms** (`16.1` GPU + `2.4` CPU) | 🔵 22.8 ms (`19.9` GPU + `2.8` CPU) | 🟢 **19.1 ms** (`3.0` ANE + `16.1` CPU) | — |
| `say_fr` (4.7 s) | 🟢 **18.1 ms** (`12.8` ANE + `5.3` CPU) | 🟢 **18.6 ms** (`13.3` ANE + `5.3` CPU) | 🟢 **15.9 ms** (`12.8` GPU + `3.0` CPU) | 🟢 18.8 ms (`15.9` GPU + `2.9` CPU) | 🟢 **16.7 ms** (`3.0` ANE + `13.6` CPU) | — |
| `long_en` (20.9 s) | 🟡 **61.4 ms** (`38.3` ANE + `23.0` CPU, 3ch) | 🟡 **62.7 ms** (`39.6` ANE + `23.0` CPU, 3ch) | 🟡 **53.4 ms** (`42.3` GPU + `11.2` CPU) | 🟡 54.8 ms (`43.4` GPU + `11.2` CPU) | 🟡 **58.5 ms** (`10.9` ANE + `47.5` CPU) | — |
| **Metal GPU load** | 🟢 **0% (free for LLMs)** | 🟢 **0% (free for LLMs)** | 🟡 Active | 🟡 Active | 🟢 **0% (free for LLMs)** | 🟡 Active |
| **Daemon boot load** | 🟡 9.1 s (once at boot) | 🟡 10.7 s (once at boot) | 🟢 **0.29 s** | 🟢 **0.22 s** | 🔴 17.8 s (once at boot) | 🟡 ~1.6 s |
| **Peak / Max RSS** | 🔵 1,261 / 1,270 MB | 🟡 2,367 / 2,375 MB | 🔵 1,263 / 120 MB | 🟡 1,871 / 142 MB | 🟢 **245 / 254 MB** | — |
| **Languages** | 25 European (auto) | 25 European (auto) | 25 European (auto) | 25 European (auto) | 7 (EN/DE/FR/ES/IT/NL/PL) | 25 European |

*Both `parakeet-ane` and `parakeet-mlx` read the exact same `model.safetensors` + `tokenizer.vocab` downloaded by `ane-dictate download`, with zero separate export step.*

## How It Works

1. **Parakeet on Apple Neural Engine (`parakeet-ane`, default — 0% GPU):**
   - Reads `model.safetensors` directly via `pread` (zero 2.5 GB mmap RSS bloat), runs FP32 log-mel (`vDSP_fft_zrip` + `cblas_sgemm`) and 8× Conv2d subsampling (branchless NEON `vld2q_f32` + AMX `cblas_sgemm` with reused scratch buffers) on CPU in **1.4–4.2 ms**.
   - Builds one canonical MILBlob v2 weight file (`~568 MiB` in `q8` via `<ios18>` `constexpr_blockwise_shift_scale` per-channel symmetric INT8, or `~1.15 GiB` in `fp16`) and compiles a single multi-procedure MIL 1.3 session (`t32` for `≤ 2.56 s` at **6.5 ms**; `main` `T=112` for `≤ 8.96 s` at **12.8 ms**) sharing one weight blob.
   - Pre-folds `linear_pos(pos_enc)` in FP32 at load time, folds BatchNorm into depthwise conv (`k=9`) and `0.5×` Macaron residual scale into `ff*_down`, runs `joint.enc` (`1024 → 640`) inside ANE, and uses **zero `transpose` ops** in attention (`[1, H, D, T]` native `matmul`).
   - Rewrites SiLU and GLU sigmoid via `0.5 · tanh(0.5 · x) + 0.5` (FP16 overflow-proof and avoiding native ANE sigmoid/SiLU approximation error), achieving **100% exact token parity** with MLX. Clips over `8.8 s` are quiet-point chunked into `≤ 8.8 s` pieces so `long_en` runs in `3 × 12.8 ms = 38.3 ms` instead of hitting the `T=264` ANE throughput cliff.
2. **Parakeet on Metal GPU via MLX (`parakeet-mlx`, optional second backend):** Fused QKV projections, precomputed pre-scaled sinusoidal relative positions, folded `0.5×` Macaron scales, BatchNorm-folded depthwise convolutions, and `mlx::core::compile(..., shapeless=true)` reach **7.6–9.5 TFLOPS** with **dynamic sequence lengths** and **~0.29 s cold start** (ideal for one-shot CLI `transcribe` without a warm daemon).
3. **CPU P-Core L2 NEON SDOT (all three decoders):** Autoregressive decoding (Parakeet TDT `[8198×640]` + 2-layer LSTM; Whistle 8-layer Kronecker-MLP + Engram + `[8199×512]` LM head) is latency-bound small GEMV where GPU per-step sync overhead hurts. Quantizing projections to **per-row symmetric INT8** shrinks working sets to **~12–18 MB** (fitting inside one 16 MB P-core L2 cache) and runs via shared ARMv8.2 NEON SDOT (`vdotq_s32`) + interactive GCD P-core lanes (`src/asr/int8_gemv.cpp`) — cutting Parakeet decode **3.6×** (`12.8 → 3.3 ms`) and Whistle decode **1.8×** (`24.6 → 13.8 ms`).

## Architecture

### Live Dictation Data Flow

```mermaid
flowchart LR
    Mic["Mic (16 kHz PCM16)"] --> AQ["AudioQueue (40 ms buf)"]
    AQ -- "20 Hz RMS" --> HUD["Liquid Glass HUD"]
    AQ -- "200 ms tick" --> VAD{"-40 dBFS Gate"}
    VAD -- "quiet" --> HUD
    VAD -- "speech" --> Enc["Encoder (ANE default / MLX GPU)"]
    Enc --> Dec["Decoder (CPU INT8 SDOT)"]
    Dec --> LA["LocalAgreement-2"]
    LA -- "pending tail + conf" --> HUD
    LA -- "committed words" --> Key["CGEvent Unicode Typing"]
```

### Enforced Module Dependency DAG

Every module is a separate CMake static library in [CMakeLists.txt](CMakeLists.txt) — `dictate_core` has zero macOS, GPU, ANE, or audio-hardware dependencies, `dictate_parakeet_ane` has zero MLX dependency (so `-DANE_DICTATE_MLX=OFF` still builds with `parakeet-ane` as default), and all 6 unit-test targets link only the module they verify:

```mermaid
flowchart TD
    CLI["cli (main, SHA-256 download)"] --> Daemon["daemon (AF_UNIX IPC, kqueue, live FSM)"]
    Daemon --> Platform["platform (AudioQueue, CGEventTap, Liquid Glass HUD)"]
    Daemon --> ASR["asr (Transcriber facade, quiet-point chunker)"]
    ASR --> PANE["asr/parakeet_ane (ANE MIL 1.3 + Accelerate, 0% GPU)"]
    ASR --> PMLX["asr/parakeet_mlx (MLX GPU, optional C++20)"]
    ASR --> Whistle["asr/whistle (ANE MIL 1.3 + CPU INT8)"]
    PANE --> PCore["asr/parakeet_core (safetensors, mel, TDT decoder)"]
    PMLX --> PCore
    PCore --> INT8["asr/int8_gemv (NEON vdotq_s32 + GCD)"]
    Whistle --> INT8
    Platform --> Core["core (types, WAV/VAD, LocalAgreement-2, config — stdlib only)"]
    ASR --> Core
    Daemon --> Core
```

## Engineering Trade-offs

| Decision | What We Chose | What We Gave Up | Why |
|---|---|---|---|
| **Default Parakeet accelerator: ANE vs MLX GPU** | `parakeet-ane` (`q8`) default; `parakeet-mlx` optional | Sub-second cold CLI startup (~9 s ANE compile vs 0.3 s MLX) | `ane-dictate` runs as a warm `brew services` daemon, so the 9 s compile happens **once at boot** while every dictation tick runs in **9–21 ms** with **0% GPU load** — leaving Metal completely free for local LLMs. Users who run one-shot CLI `transcribe` without a daemon can pass `--backend parakeet-mlx`. |
| **ANE bucket sizes: `{32, 112}` + 8.8 s chunking vs `T=264`** | Two shared-weight buckets (`2.56 s` / `8.96 s`) | Single-pass 21 s ANE evaluation | Covers 100% of live dictation ticks (6 s bounded window) in **6.5–12.8 ms**, avoids the 54 ms `T=264` ANE throughput cliff, and cuts boot compile time in half. |
| **ANE SiLU/sigmoid: `0.5·tanh(0.5·x)+0.5` vs native MIL ops** | Rewritten overflow-proof `tanh` identity | ~0.5 ms per eval | Native ANE SiLU/sigmoid error (up to `0.0146`) is amplified ~200× by BatchNorm-folded depthwise convs; the `tanh` rewrite cuts drift to weight-quantization floor with 100% token parity. |
| **Decoders: CPU INT8 NEON SDOT vs GPU** | Per-row symmetric INT8 on P-core L2 (`12–18 MB`) | FP32 decoder weights | Greedy TDT/autoregressive steps are tiny GEMVs where GPU command-buffer sync dominates. Keeping weights inside one 16 MB P-core L2 cuts Parakeet decode **3.6×** and Whistle **1.8×**. |
| **Streaming edits: LocalAgreement-2 vs retraction** | Monotone commit (never sends synthetic Backspaces) | Instant emission of the very last unfinished word | Synthetic Backspaces corrupt terminals, Vim modes, and undo stacks. Holding the tail for 2 ticks (or 450 ms pause) while showing uncommitted words immediately in the HUD avoids every retraction hazard. |
| **Text injection: `CGEvent` Unicode vs clipboard** | `CGEventKeyboardSetUnicodeString` | Zero-permission paste shortcuts | Never touches or clobbers system pasteboard / Raycast / Alfred / CopyClip history, while preserving UTF-16 surrogate pairs and combining marks. |
| **Silence gating: `-40 dBFS` energy floor vs neural VAD** | Deterministic 100 ms max-frame RMS gate | Speech-vs-music classification | Zero extra model/RAM/latency; prevents per-utterance mel normalization from amplifying `-55..-45 dBFS` room tone into hallucinations. |

## Configuration

Configure the background service persistently (survives `brew upgrade`) in `~/.config/ane-dictate/config` (or `$XDG_CONFIG_HOME/ane-dictate/config`, `$ANE_DICTATE_CONFIG`):

```ini
# Precedence: CLI flags > environment variables > config file > defaults
backend   = parakeet-ane   # parakeet-ane (default, alias: parakeet) | parakeet-mlx | whistle
precision = q8             # q8 (default) | fp16 | q4 (parakeet-mlx only)
lang      = auto           # auto | en | de | fr | es | it | nl | pl
hotkey    = true           # true | false
# model   = ~/Library/Application Support/ane-dictate/parakeet
# socket  = ~/run/ane-dictate.sock
```

Apply changes with `brew services restart ane-dictate` and verify with `ane-dictate doctor`.

### CLI Usage

```sh
ane-dictate serve [--backend parakeet-ane|parakeet-mlx|whistle] [--precision q8|fp16|q4]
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

Requires macOS on Apple silicon (`arm64`), Xcode Command Line Tools, CMake ≥ 3.28, and optionally `brew install mlx` (pass `-DANE_DICTATE_MLX=OFF` to build without MLX — `parakeet-ane` remains the default):

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j
ctest --test-dir build --output-on-failure
```

`CMakeLists.txt` fetches [avion23/ane-native](https://github.com/avion23/ane-native) at commit `68426f1` (`ane-dictate-sdk` branch combining upstream `paoloanzn/ane-native` with `O_EXLOCK` stale-stage recovery, `4 GiB − 1 B` weight cap + chunked `write()`, MILBlob v2 dtypes 1–17, and per-file descriptor weights). Upstream PRs to `paoloanzn/ane-native`: [PR #3](https://github.com/paoloanzn/ane-native/pull/3) (1×1 transfer fast path, **merged**), [PR #1](https://github.com/paoloanzn/ane-native/pull/1) (stale-stage recovery), [PR #2](https://github.com/paoloanzn/ane-native/pull/2) (session lifetime), [PR #13](https://github.com/paoloanzn/ane-native/pull/13) (`4 GiB − 1 B` weight cap), [PR #14](https://github.com/paoloanzn/ane-native/pull/14) (MILBlob v2 dtypes 1–17), and [PR #15](https://github.com/paoloanzn/ane-native/pull/15) (multi-file descriptor hashing). Pass `-DANE_NATIVE_SOURCE_DIR=/path/to/ane-native` to build offline.

</details>

## Contributing

Issues and pull requests are welcome. Before opening a PR, please run all 6 test targets cleanly with `-Wall -Wextra -Wpedantic`:

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release && cmake --build build -j
ctest --test-dir build --output-on-failure
```

> [!NOTE]
> - **macOS Apple silicon only:** relies on Apple Neural Engine, optional Metal/MLX, CoreAudio, CoreGraphics, and AppKit.
> - **No text retraction:** LocalAgreement-2 never sends synthetic Backspaces into your active document, so words are held until two ticks agree (or 450 ms of trailing quiet / stop). Uncommitted words appear immediately in the floating HUD.
> - **Daemon logs:** `$(brew --prefix)/var/log/ane-dictate.log`.

## License

Apache-2.0. Speech model weights (`mlx-community/parakeet-tdt-0.6b-v3` and `Cactus-Compute/whistle`) are downloaded separately under their respective licenses.
