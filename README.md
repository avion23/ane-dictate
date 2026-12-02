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
- **Live streaming + confidence HUD:** runs LocalAgreement-2 every 200 ms, bounds continuous-speech windows to ~2 s of committed context using Parakeet's TDT token timestamps (keeping ticks flat at ~12–20 ms even over 5-minute monologues), displays uncommitted pending words immediately in a non-activating frosted `NSPanel` with a logit-probability confidence hairline (green → amber → orange), and flushes the final word automatically after a 450 ms speech pause.
- **Crash-safe & composable:** exposes a line-oriented Unix domain socket (`START`, `STOP`, `ABORT`, `STATUS`, `TRANSCRIBE`) with `O_EXLOCK` lockfiles and `kqueue` signal handling.

## Benchmarks & Hardware Roofline (Apple M4 Max)

Reproduce on your own Mac (generates deterministic speech + room-noise clips via macOS `say` / `afconvert`, zero repo audio assets needed):

```sh
python3 benchmarks/bench.py --backend parakeet --precision q8
```

Measured on an Apple M4 Max (12 P-cores, 16 MB L2, 546 GB/s unified memory) with 100% exact transcript parity against `parakeet-mlx` across English, German, French, and 21 s clips:

| Clip | Python `parakeet-mlx` (FP32) | `ane-dictate` Parakeet `q8` (GPU + CPU INT8) | `ane-dictate` Whistle (ANE + CPU INT8) |
|---|---:|---:|---:|
| `0.5 s` | — | **6.0 ms** (`5.3` GPU + `0.6` CPU) | **—** |
| `2.0 s` | — | **10.0 ms** (`9.3` GPU + `0.7` CPU) | **—** |
| `7.4 s` (`say_en`) | 99.1 ms | **21.3 ms** (`17.3` GPU + `3.9` CPU) | **17.2 ms** (`3.2` ANE + `13.8` CPU) |
| `20.9 s` (`long_en`) | — | **56.8 ms** (`44.8` GPU + `12.1` CPU) | **58.7 ms** (`10.6` ANE + `47.2` CPU) |
| **Cold load + warmup** | ~1.6 s (first pass) | **~0.4 s** (warm on first press) | **~19 s** (ANE MIL compile) |
| **Resident RAM (RSS)** | — | **120 MB** (`q8` / `q4`) | ~140 MB |
| **Languages** | 25 European | 25 European (auto-detected) | 7 (EN/DE/FR/ES/IT/NL/PL) |

### Why Parakeet runs on Metal GPU + CPU INT8 SDOT while Whistle runs on ANE

This project started by compiling [Whistle](https://huggingface.co/Cactus-Compute/whistle) directly onto the Apple Neural Engine via a custom MIL 1.3 / MILBlob v2 compiler ([scripts/ir.py](scripts/ir.py), [scripts/export.py](scripts/export.py)) and [ane-native](https://github.com/avion23/ane-native). Whistle's ANE encoder takes **3.0 ms**, and quantizing its CPU decoder projections to per-row INT8 NEON SDOT (`vdotq_s32`) + vectorized `vvexpf` softmax cut its decode time **1.8×** (`24.6 → 13.8 ms` on 7.4 s, `84.5 → 47.2 ms` on 20.9 s).

When adding **NVIDIA Parakeet TDT 0.6B v3** (604M parameters, far higher accuracy), hardware probes of 24-layer Parakeet FastConformer stacks directly on the M4 Max ANE showed:

1. **Real Parakeet weights on ANE vs Metal GPU:** Raising `ane-native`'s 256 MiB software cap lets all 24 real FastConformer layers compile in **one ANE session** (`578 MiB` W8A16 INT8 via `constexpr_affine_dequantize`, or `1153 MiB` FP16) with **100% token-exact transcripts** across EN/DE/FR/21 s clips. However, real-weight benchmarks on M4 Max show ANE W8A16 takes **12.1–12.4 ms** at `T=96` (plus ~2–4 ms for mel + 8× subsampling, tying MLX GPU `q8` at **13.6–18.0 ms** total) and **53.7 ms** at `T=264` (slower than MLX GPU `q8`'s **50.2 ms**), while adding **4.6–8.3 s** cold compile per static bucket and larger activation drift from ANE's approximate SiLU/sigmoid/softmax (`2.96–9.79%` rel L2, reducible to `2.4–3.7%` by rewriting activations).
2. **Metal GPU encoder hits 82–92% of MLX GEMM roof:** Fused QKV projections, precomputed pre-scaled sinusoidal relative positions, folded 0.5× Macaron residual scales, BatchNorm-folded depthwise convolutions, and `mlx::core::compile(..., shapeless=true)` reach **7.6–9.5 TFLOPS** on M4 Max with **100% exact token parity** (`0.16–0.90%` rel L2), dynamic sequence lengths, and 0.4 s cold start.
3. **Why the TDT decoder runs on CPU (not GPU):** Greedy TDT decoding executes one small GEMV (`[8198×640]` + 2-layer LSTM) per step with data-dependent duration skips. On the GPU, per-step Metal command-buffer syncs cost 12.8–41.2 ms. Moving the decoder to CPU with **per-row symmetric INT8 NEON SDOT (`vdotq_s32`)** shrinks its working set to **~12 MB** (fitting entirely inside one 16 MB P-core L2 cache) across `min(6, P-cores)` interactive GCD lanes — cutting decode time **3.6×** (`12.8 ms → 3.5 ms` on 7.4 s, `41.2 ms → 12.0 ms` on 20.9 s) with **100% exact token parity**.

## Architecture

```text
  F18 / Ctrl+Cmd+D / Escape          16 kHz PCM16 mic
             │                              │
      [CGEventTap]                    [AudioQueue]
             │                              │
             ▼                              ▼
        Live Session ───────► Sliding Window (200 ms tick, 450 ms pause flush)
             │                              │
             │              ┌───────────────┴───────────────┐
             │              ▼                               ▼
             │     Parakeet TDT 0.6B v3 (default)    Whistle 80M (--backend whistle)
             │     • Metal/MLX FastConformer (q8)    • Custom MIL 1.3 / MILBlob v2 on ANE
             │     • CPU INT8 NEON SDOT TDT decoder  • CPU INT8 NEON SDOT decoder (Kronecker MLP)
             │              └───────────────┬───────────────┘
             │                              ▼
             │                      LocalAgreement-2
             │                    ┌─────────┴─────────┐
             ▼                    ▼                   ▼
     [NSPanel Floating HUD]  Pending tail      Committed words
     (non-activating pill)   shown live        typed via CGEvent
                             (~120 ms)         (zero clipboard)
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

`CMakeLists.txt` currently fetches [avion23/ane-native](https://github.com/avion23/ane-native) at commit `bbca4b4` (our fork of [paoloanzn/ane-native](https://github.com/paoloanzn/ane-native) adding `O_EXLOCK` stale staging-directory recovery, open upstream as [PR #1](https://github.com/paoloanzn/ane-native/pull/1); our 1×1 transfer fast path is already merged upstream in [PR #3](https://github.com/paoloanzn/ane-native/pull/3)). Once PR #1 lands upstream, `ane-dictate` will point directly at `paoloanzn/ane-native` releases. Pass `-DANE_NATIVE_SOURCE_DIR=/path/to/ane-native` to build offline.

## Contributing

Issues and pull requests are welcome. Before opening a PR, please run both test targets cleanly with `-Wall -Wextra -Wpedantic`:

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
