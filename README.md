# ane-dictate

Native local live dictation for Apple silicon Macs (C++17 / C++20 / Objective-C++). Press **F18** (or **Ctrl+Cmd+D**) in any app, speak, and watch words appear live at your cursor with a floating non-activating HUD — **no cloud, no Python at runtime, no Electron, no Hammerspoon, and zero clipboard pollution**.

On an Apple M4 Max, the default backend (**Parakeet TDT 0.6B v3**, 25 European languages) transcribes a 7.4 s utterance in **21 ms** (**4.6× faster than Python `parakeet-mlx`**) using **120 MB RSS** and **0.4 s** cold start. A second built-in backend (**Whistle 80M**) runs a hand-written MIL 1.3 / MILBlob v2 compiler directly on the **Apple Neural Engine**.

## Quickstart (macOS arm64)

```sh
brew tap avion23/ane-dictate https://github.com/avion23/ane-dictate
brew install avion23/ane-dictate/ane-dictate
ane-dictate download                     # fetches & SHA-256-verifies Parakeet TDT 0.6B v3 (2.5 GB)
brew services start ane-dictate
ane-dictate doctor                       # checks model, daemon, and Accessibility permission
```

1. Allow `ane-dictate` once in **System Settings → Privacy & Security → Accessibility** (hotkeys and HUD attach automatically within 2 s — no restart required).
2. Press **F18** or **Ctrl+Cmd+D** to start/stop dictating; press **Escape** to cancel. macOS prompts for microphone access on your first recording.
3. Optional: remap the MacBook dictation key to F18 (until reboot):
   ```sh
   python3 "$(brew --prefix)/share/ane-dictate/scripts/keymap.py" apply
   ```

## Why This Exists

Most local macOS dictation tools either wrap Python (`whisper.cpp` / `mlx-whisper` / `parakeet-mlx` via scripts), paste through the system clipboard (clobbering clipboard history in CopyClip/Raycast/Alfred), or wait until you stop talking before emitting text.

`ane-dictate` is a single ~440 KB native daemon that stays warm in the background:

- **Zero clipboard touch:** injects committed UTF-8 text via `CGEventKeyboardSetUnicodeString` (preserving surrogate pairs and combining marks).
- **Live streaming + Liquid Glass telemetry HUD:** runs LocalAgreement-2 every 200 ms, bounds continuous-speech windows to ~2 s of committed context using Parakeet's TDT token timestamps (keeping ticks flat at ~12–20 ms even over 5-minute monologues), displays uncommitted pending words immediately in a non-activating floating pill (`NSGlassEffectView` on macOS 26+, frosted `NSVisualEffectView` + top-lit rim on macOS 13–15) with a real 20 Hz 5-bar microphone waveform calibrated to the `-40 dBFS` speech gate, logit-softmax confidence indicator, tabular tick latency (`14 ms`), and backend tag (`MLX`/`ANE`), and flushes the final word automatically after a 450 ms speech pause.
- **Crash-safe & composable:** exposes a line-oriented Unix domain socket (`START`, `STOP`, `ABORT`, `STATUS`, `TRANSCRIBE`) with `O_EXLOCK` lockfiles and `kqueue` signal handling.

## Benchmarks & Hardware Roofline (Apple M4 Max)

Reproduce on your own Mac (generates deterministic speech + room-noise clips via macOS `say` / `afconvert`, zero repo audio assets needed):

```sh
python3 benchmarks/bench.py --backend parakeet --precision q8
python3 benchmarks/bench.py --backend whistle
```

### 1. Shipped Backends (End-to-End Wall Time, Warm Median)

Measured on an Apple M4 Max (12 P-cores, 16 MB L2, 546 GB/s unified memory) with **100% exact token parity** against `parakeet-mlx` across English, German, French, and 21 s clips:

| Clip | Python `parakeet-mlx` (FP32) | `ane-dictate` Parakeet `q8` (MLX GPU + CPU INT8) | `ane-dictate` Parakeet `fp16` (MLX GPU + CPU INT8) | `ane-dictate` Whistle (ANE + CPU INT8) |
|---|---:|---:|---:|---:|
| `0.5 s` | — | **6.0 ms** (`5.3` GPU + `0.6` CPU) | — | — |
| `2.0 s` | — | **10.0 ms** (`9.3` GPU + `0.7` CPU) | — | — |
| `7.4 s` (`say_en`) | 99.1 ms | **21.3 ms** (`17.3` GPU + `3.9` CPU) | 26.2 ms (`22.3` GPU + `3.9` CPU) | **17.2 ms** (`3.2` ANE + `13.8` CPU) |
| `say_de` (~5.3 s) | — | **19.5 ms** (`16.9` GPU + `2.6` CPU) | 24.5 ms (`21.9` GPU + `2.6` CPU) | **19.0 ms** (`3.0` ANE + `15.8` CPU) |
| `say_fr` (~4.7 s) | — | **16.5 ms** (`13.6` GPU + `2.9` CPU) | 20.0 ms (`17.1` GPU + `2.9` CPU) | **16.6 ms** (`3.0` ANE + `13.4` CPU) |
| `20.9 s` (`long_en`) | — | **56.8 ms** (`44.8` GPU + `12.1` CPU) | 59.2 ms (`47.1` GPU + `12.1` CPU) | **58.7 ms** (`10.6` ANE + `47.2` CPU) |
| **Cold load + warmup** | ~1.6 s | **~0.3–0.4 s** | **~0.3–0.4 s** | **~19 s** (ANE MIL compile) |
| **Resident RAM (RSS)** | — | **120–156 MB** | ~240 MB | ~140 MB |
| **Languages** | 25 European | 25 European (auto) | 25 European (auto) | 7 (EN/DE/FR/ES/IT/NL/PL) |

*Note: quantizing Whistle's CPU decoder to per-row INT8 NEON SDOT + `vvexpf` softmax cut its decode time **1.8×** (`24.6 → 13.8 ms` on `say_en`, `84.5 → 47.2 ms` on `long_en`).*

### 2. Real Parakeet TDT 0.6B v3 Weights: ANE vs MLX Metal GPU

We also compiled all 24 real FastConformer layers of Parakeet TDT 0.6B v3 directly onto the M4 Max ANE in **one single session** (after probing `_ANEInMemoryModel`'s true weight ceiling up to `4 GiB − 1 B` and fixing `ane-native`'s 256 MiB cap, MILBlob v2 dtype table, and multi-file descriptor hashing):

| Encoder Variant (Real Weights) | Weights | Cold Compile / Load | `say_en` (`T=93`) | `say_de` (`T=66`) | `say_fr` (`T=59`) | `long_en` (`T=262`) | Rel L2 vs FP32 | Tokens vs FP32 |
|---|---:|---|---:|---:|---:|---:|---:|---|
| ANE FP16 (24 layers only, padded `T=96/264`) | 1153 MiB | 5.1 s / 10.0 s | 13.0 ms | 13.0 ms | 13.0 ms | 60.4 ms | 2.15–6.22% | **100% identical** |
| **ANE W8A16 INT8** (`constexpr_affine_dequantize`) | **578 MiB** | 4.6 s / 8.3 s | **12.4 ms** | **12.3 ms** | **12.1 ms** | **53.7 ms** | 2.96–9.79% | **100% identical** |
| MLX GPU `fp16` (full encoder incl. mel + subsampling) | ~1200 MiB | **0.27 s** | 22.3 ms | 21.9 ms | 17.1 ms | **47.1 ms** | **0.16–0.90%** | **100% identical** |
| **MLX GPU `q8`** (full encoder, shipped default) | **~600 MiB** | **0.26 s** | 18.0 ms | 16.9 ms | 13.6 ms | 50.2 ms | — | **100% identical** |

### How It Works Across All Three Accelerators

1. **Apple Neural Engine (Whistle encoder + Parakeet ANE study):** ANE executes MIL 1.3 / MILBlob v2 graphs at ~120 GB/s of weight bandwidth (`3.0 ms` for Whistle's 80M encoder; `5.1 ms` at `T=7` and `12.1–12.4 ms` at `T=96` for 24-layer Parakeet W8A16 INT8). On M4 Max, ANE INT8 weights stay compressed as real `int8` bytes and dequantize on the fly into FP16 MACs (giving 2× speedup for `T ≤ 64`, 5–10% at `T ≥ 88`, and 50% smaller weights). However, for Parakeet 0.6B, adding ~2–4 ms for mel + 8× subsampling makes ANE roughly tie MLX `q8` at 7 s and lose at 21 s (`53.7+ ms` vs `50.2 ms`), while paying 4.6–10 s compile per static bucket and larger activation drift from ANE's approximate SiLU/sigmoid/softmax (reducible to `0.87–1.63%` FP16 / `2.4–3.7%` INT8 by rewriting SiLU as `x·(0.5·tanh(x/2)+0.5)` and sigmoid as `1/(1+exp(-x))`).
2. **Metal GPU via MLX (Parakeet encoder, default):** Fused QKV projections, precomputed pre-scaled sinusoidal relative positions, folded `0.5×` Macaron residual scales, BatchNorm-folded depthwise convolutions, and `mlx::core::compile(..., shapeless=true)` hit **7.6–9.5 TFLOPS** (82–92% of MLX GEMM roof) with **dynamic sequence lengths**, **0.3 s cold load**, and **0.16–0.90% rel L2**.
3. **CPU P-Core L2 NEON SDOT (both decoders):** Autoregressive decoding (Parakeet TDT `[8198×640]` + 2-layer LSTM; Whistle 8-layer Kronecker-MLP + Engram + `[8199×512]` LM head) is latency-bound small GEMV where GPU per-step sync overhead hurts. Quantizing projections to **per-row symmetric INT8** shrinks working sets to **~12–18 MB** (fitting inside one 16 MB P-core L2 cache) and runs via shared ARMv8.2 NEON SDOT (`vdotq_s32`) + interactive GCD P-core lanes (`src/asr/int8_gemv.cpp`) — cutting Parakeet decode **3.6×** (`12.8 → 3.5 ms`) and Whistle decode **1.8×** (`24.6 → 13.8 ms`).

## Architecture

```text
  src/cli/        Composition root: CLI parser, doctor, SHA-256 model download
      │
      ├──► src/daemon/    IPC (AF_UNIX, O_EXLOCK, getpeereid) + kqueue reactor + live FSM
      ├──► src/platform/  macOS edge adapters: AudioQueue mic, CGEventTap/Unicode, AppKit HUD
      └──► src/asr/       Transcriber facade + shared NEON SDOT INT8 GEMV
             ├── whistle/   ANE MIL 1.3 encoder (ane-native) + CPU INT8 decoder
             └── parakeet/  Metal/MLX FastConformer (q8) + CPU INT8 TDT decoder
      │
      ▼
  src/core/       Pure domain logic (zero OS/GPU/ANE deps): types, WAV/VAD, LocalAgreement-2, config
```

## Usage

```sh
ane-dictate serve [--backend parakeet|whistle] [--precision q8|fp16|q4]
                  [--model DIR] [--socket PATH] [--lang auto|en|de|fr|es|it|nl|pl] [--no-hotkey]
ane-dictate download [--model DIR]          # download & verify Parakeet TDT 0.6B v3
ane-dictate doctor [--socket PATH]          # inspect models, daemon, and Accessibility
ane-dictate start | abort | status          # control daemon over Unix socket
ane-dictate stop [--lang LANG]              # stop recording and print transcript to stdout
ane-dictate transcribe [--backend ...] CLIP.wav   # mono 16 kHz PCM16 or float32 WAV
ane-dictate --version
```

Environment variables: `ANE_DICTATE_BACKEND` (`parakeet` or `whistle`), `ANE_DICTATE_PRECISION` (`q8`, `fp16`, `q4`), `ANE_DICTATE_MODEL`, `ANE_DICTATE_SOCKET`, `ANE_DICTATE_CONFIG`.

### Configuration File

Configure the background service persistently (survives `brew upgrade`) in `~/.config/ane-dictate/config` (`$XDG_CONFIG_HOME/ane-dictate/config`, or `$ANE_DICTATE_CONFIG`):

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

### Unix Socket Protocol

One line per connection on `$TMPDIR/ane-dictate.sock` (mode `0600`, peer UID verified via `getpeereid`), replying `OK [text]` or `ERR message`:

```text
START
STOP [lang]
ABORT
STATUS
TRANSCRIBE /absolute/path.wav [lang]
```

### Optional Whistle ANE Backend

```sh
uv run --script "$(brew --prefix)/share/ane-dictate/scripts/export.py" --download \
  --out "$HOME/Library/Application Support/ane-dictate/model"
ane-dictate serve --backend whistle
```

## Building from Source

Requires macOS on Apple silicon (`arm64`), Xcode Command Line Tools, CMake ≥ 3.28, and `brew install mlx` (pass `-DANE_DICTATE_MLX=OFF` to build Whistle-only without MLX):

```sh
cmake -S . -B build
cmake --build build -j
ctest --test-dir build --output-on-failure
```

`CMakeLists.txt` currently fetches [avion23/ane-native](https://github.com/avion23/ane-native) at commit `bbca4b4` (forked from [paoloanzn/ane-native](https://github.com/paoloanzn/ane-native) with `O_EXLOCK` stale staging-directory recovery). Upstream contributions to `paoloanzn/ane-native`: [PR #3](https://github.com/paoloanzn/ane-native/pull/3) (1×1 transfer fast path, **merged**), [PR #1](https://github.com/paoloanzn/ane-native/pull/1) (stale-stage recovery), [PR #2](https://github.com/paoloanzn/ane-native/pull/2) (session lifetime), [PR #13](https://github.com/paoloanzn/ane-native/pull/13) (`4 GiB − 1 B` weight cap), [PR #14](https://github.com/paoloanzn/ane-native/pull/14) (MILBlob v2 dtypes 1–17), and [PR #15](https://github.com/paoloanzn/ane-native/pull/15) (multi-file descriptor hashing). Once these land in an upstream release, `ane-dictate` will point directly at `paoloanzn/ane-native`. Pass `-DANE_NATIVE_SOURCE_DIR=/path/to/ane-native` to build offline.

## Contributing

Issues and pull requests are welcome. Before opening a PR, please run all 5 test targets cleanly with `-Wall -Wextra -Wpedantic`:

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release && cmake --build build -j
ctest --test-dir build --output-on-failure
```

## Trade-offs & Notes

- **macOS Apple silicon only:** relies on Metal/MLX, Apple Neural Engine, CoreAudio, CoreGraphics, and AppKit.
- **No text retraction:** LocalAgreement-2 never sends synthetic Backspaces into your active document, so words are held until two ticks agree (or 450 ms of trailing quiet / stop). Uncommitted words appear immediately in the floating HUD.
- **Accessibility across Homebrew upgrades:** macOS TCC keys ad-hoc binaries to their versioned Cellar path. To preserve Accessibility across upgrades, sign the binary with a persistent local Code Signing certificate in Keychain Access (`codesign --force --sign "Your Cert" --identifier io.github.avion23.ane-dictate "$(brew --prefix)/opt/ane-dictate/bin/ane-dictate"`).
- **Daemon logs:** `$(brew --prefix)/var/log/ane-dictate.log`.

## License

Apache-2.0. Speech model weights (`mlx-community/parakeet-tdt-0.6b-v3` and `Cactus-Compute/whistle`) are downloaded separately under their respective licenses.
