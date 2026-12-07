<div align="center">

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/logo-dark.svg">
  <source media="(prefers-color-scheme: light)" srcset="assets/logo-light.svg">
  <img alt="ane-dictate — Neural Engine speech recognition for Apple silicon" src="assets/logo-light.svg" width="430">
</picture>

<br/>

[![Release](https://img.shields.io/github/v/tag/avion23/ane-dictate?label=version&style=flat-square&color=0F172A&labelColor=1E293B)](https://github.com/avion23/ane-dictate/tags)
[![Platform](https://img.shields.io/badge/macOS%20%26%20iOS%20Core-Apple%20silicon%20(arm64)-0F172A?style=flat-square&logo=apple&logoColor=white&labelColor=1E293B)](#quickstart)
[![Language](https://img.shields.io/badge/C%2B%2B17%20%2F%20C%2B%2B20-ObjC%2B%2B-0F172A?style=flat-square&labelColor=1E293B)](#architecture)
[![Accelerators](https://img.shields.io/badge/ANE%20%2B%20NEON%20SDOT-0%25%20GPU-0F172A?style=flat-square&labelColor=1E293B)](#benchmarks)
[![License](https://img.shields.io/badge/license-Apache--2.0-0F172A?style=flat-square&labelColor=1E293B)](LICENSE)

<p>
  Press <strong>F18</strong> or <strong>Ctrl+Cmd+D</strong> in any macOS window, speak naturally across 25 European languages, and watch words settle live at your cursor.<br/>
  <strong>0% Metal GPU by default · No cloud · No Python at runtime · Zero clipboard or synthetic Backspace touch</strong>
</p>

<p>
  <a href="#quickstart">Quickstart</a> ·
  <a href="#benchmarks">Benchmarks</a> ·
  <a href="#streaming--hardware-design">Design</a> ·
  <a href="#architecture">Architecture</a> ·
  <a href="docs/ane-hardware.md">ANE Hardware</a> ·
  <a href="docs/weight-optimization.md">Weight Optimization</a> ·
  <a href="#configuration--cli">Configuration</a>
</p>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/hud-preview-dark.svg">
  <source media="(prefers-color-scheme: light)" srcset="assets/hud-preview-light.svg">
  <img alt="ane-dictate floating 300x38 Liquid Glass HUD" src="assets/hud-preview-light.svg" width="660">
</picture>

</div>

`ane-dictate` is a native C++ speech-recognition daemon (`~640 KB` binary) engineered from first principles for Apple silicon desktops and mobile devices. Local developer machines increasingly keep the Metal GPU and unified memory bus saturated with language models, shaders, and editors, while cloud dictation trades away privacy and tail-latency predictability. Instead of competing for GPU compute, `ane-dictate` places all 24 FastConformer layers and the joint encoder projection of **Parakeet TDT 0.6B v3** onto the Apple Neural Engine at **0% GPU utilization**, while running the autoregressive Token-and-Duration Transducer (TDT) decoder inside P-core L2 cache through hand-vectorized 8-row NEON `vdotq_s32` INT8 matrix-vector kernels.

Two Neural Engine execution paths share the same lock-free C++ streaming core, mel STFT frontend, INT8 decoder, and Aho-Corasick custom-vocabulary engine. On macOS, `parakeet-ane` compiles `model.safetensors` directly into an in-memory `MILBlob v2` W8A16/FP16 graph (`16.5 ms` on a `5.6 s` utterance, `0%` GPU). Across both macOS and iOS, `parakeet-coreml` schedules `100%` of encoder operations onto the Neural Engine through public `CoreML.framework` APIs (`17.4 ms` on M4 Max, `82–106 ms` warm boot, and `152 MB` resident footprint). The companion iOS application and multilingual Bayesian keyboard (**Silba**) embeds this exact C++ core via `ANE_DICTATE_COREML_ONLY=1`, sustaining `211–232×` real-time batch throughput and `22.1 ms` `100 ms`-tick live streaming on an iPhone 14 Pro Max A16 Neural Engine without private symbols.

## Quickstart

Install the prebuilt daemon from the Homebrew tap, fetch the ANE-conditioned Parakeet TDT 0.6B v3 checkpoint (`avion23/parakeet-tdt-0.6b-v3-ane`, or pass `--stock` for unedited upstream weights), and start the background `launchd` service:

```sh
brew tap avion23/ane-dictate https://github.com/avion23/ane-dictate
brew install avion23/ane-dictate/ane-dictate
ane-dictate download
brew services start ane-dictate
ane-dictate doctor
```

Grant `ane-dictate` permission under **System Settings → Privacy & Security → Accessibility** so `CGEventTap` can listen for global hotkeys and inject committed UTF-8 keystrokes directly at the active cursor (`ane-dictate doctor` verifies when the tap attaches). Pressing **F18** or **Ctrl+Cmd+D** toggles live dictation, and **Escape** aborts the active utterance without typing anything further. Even before Accessibility is granted, a Carbon `RegisterEventHotKey` fallback lets the hotkey start and stop recording while waiting for macOS TCC approval, upgrading seamlessly to the full event tap the instant permission lands. To use the physical MacBook dictation key (`F5` / microphone key) as a single-key trigger until reboot, run `python3 "$(brew --prefix)/share/ane-dictate/scripts/keymap.py" apply`.

<details>
<summary><strong>Preserve Accessibility permission across Homebrew upgrades</strong></summary>

macOS TCC binds Accessibility grants to a binary's code-signing identity, and ad-hoc linker signatures change on every rebuild. [`scripts/sign_local.sh`](scripts/sign_local.sh) creates a persistent local self-signed identity (`ane-dictate Local Signer`, identifier `io.github.avion23.ane-dictate`) in your login keychain so macOS retains the grant across upgrades:

```sh
"$(brew --prefix)/share/ane-dictate/scripts/sign_local.sh" --init   # once: creates identity in login keychain and signs
brew services restart ane-dictate                                  # grant Accessibility one final time
```

Re-run `sign_local.sh` (without `--init`) and restart `brew services` after `brew upgrade ane-dictate`; Homebrew's sandboxed post-install environment isolates `HOME` and cannot read your login keychain automatically.

</details>

## Benchmarks

<div align="center">
<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/benchmarks-dark.svg">
  <source media="(prefers-color-scheme: light)" srcset="assets/benchmarks-light.svg">
  <img alt="Apple M4 Max and iPhone 14 Pro Max ANE latency benchmarks" src="assets/benchmarks-light.svg" width="760">
</picture>
</div>

On an **Apple M4 Max**, [`bench/latency.py`](bench/latency.py) measures warm end-to-end wall latency across short (`5.6 s`) and long (`17.9 s`) clips, while [`ane-weights eval quality`](python/ane_weights/eval/quality.py) scores live and batch word error rate across a 34-clip disturbed-speech suite covering room reverb (`RT60 = 450 ms`), `+12 dB` SNR pink noise with DC offset, `-50 dBFS` quiet drop-offs, breath pauses, and non-speech transients. Under `MLComputePlan`, `parakeet-coreml` schedules `100%` of its graph onto the Neural Engine (`1,729 / 1,729` ops with `--fast-ane` and `2,093 / 2,093` with analytic `tanh` activations), matching raw MIL throughput within one millisecond while cutting resident memory by nearly an order of magnitude:

| Backend | `short_en` (5.6 s) | `long_en` (17.9 s) | Warm Boot | Peak RSS | Live WER (Raw / Norm) | Live Lag (mean / p90) | NonSpeech | GPU |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| **`parakeet-coreml` `q4`** *(Hybrid Q4 + BOS-Shield F16 Head)* | **17.40 ms** | **59.50 ms** | **82–106 ms** | **152–161 MB** | **2.79% / 2.17%** *(batch **2.17% / 1.55%**)* | **443 / 760 ms** | `0` | **0%** |
| **`parakeet-ane` `q8`** *(direct MIL 1.3)* | **16.50 ms** | **57.10 ms** | 12.1–12.3 s | 1.42 GB | **2.01% / 1.39%** | **467 / 700 ms** | `0` | **0%** |
| `parakeet-mlx` `q8` *(optional C++ Metal)* | *20.3 ms (7.4 s)* | *53.4 ms (20.9 s)* | 290 ms | 1.26 GB | 100% token parity | — | `0` | Metal |
| `whistle` *(80M Conformer ANE, 7 langs)* | *17.1 ms (7.4 s)* | *58.5 ms (20.9 s)* | 17.8 s | 245 MB | — | — | — | **0%** |

On physical mobile silicon (**iPhone 14 Pro Max**, `A16 Bionic`, 16-core ANE running the exact `coreml_q4` bundle at `2,089 / 2,089` ANE ops), batch transcription completes a `5.855 s` utterance in **`27.48 ms` p50** (`19.00 ms` ANE encoder, `2.60 ms` NEON INT8 decoder, `4.59 ms` STFT mel frontend — **`211.1×` real-time**, reaching **`216.2×`** at `-50 dBFS` quiet speech, **`227.9×`** at `+12 dB` SNR noise, and **`231.8×`** at `-1 dBFS` peak) inside a `149.5 MB` loaded footprint with `0.0%` normalized WER and `0` non-speech hallucinations. In `100 ms`-tick live streaming, active ticks complete in **`22.09 ms` p50** (`17.2 ms` encoder) with **`23.70 ms` final-word stop lag** and `165.4 MB` peak RSS, while the 5-phase silence gate freezes the Neural Engine across pauses (`0` ANE passes throughout settled silence and `0.15 ms` stop latency after a pause).

Across European languages ([`ane-weights eval multilingual`](python/ane_weights/eval/multilingual.py)), `parakeet-coreml:q4` achieves `0.0%` live normalized WER on English, `5.26%` on French and Spanish, `10.34%` on German (retaining `100%` of German `"um"` and `"er"` lexical tokens via language-aware hesitation filtering), `11.76%` on Italian, and `12.50%` live (`6.25%` batch) on Dutch. Enabling runtime BPE hotword shallow fusion (`--vocab`) lifts domain-jargon recall from `25.0%` to **`81.25%` in batch** and **`75.0%` in live streaming** with zero silence insertions and zero clean-control regressions.

<details>
<summary><strong>Reproduce latency &amp; disturbed-speech WER benchmarks</strong></summary>

```sh
python3 bench/latency.py --backend parakeet-ane --precision q8
python3 bench/latency.py --backend parakeet-coreml --precision q4
python3 bench/latency.py --backend parakeet-mlx --precision q8

# Regression gate against a recorded JSON baseline (exits 1 if median wall time regresses >10%):
python3 bench/latency.py --json baseline.json
python3 bench/latency.py --baseline baseline.json --max-regression-pct 10

# 34-clip disturbed & live-streaming WER suite:
uv run ane-weights eval quality \
  --configs parakeet-ane:q8:batch parakeet-ane:q8:live parakeet-coreml:q4:batch parakeet-coreml:q4:live
```

</details>

## Streaming & Hardware Design

<div align="center">
<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/dataflow-dark.svg">
  <source media="(prefers-color-scheme: light)" srcset="assets/dataflow-light.svg">
  <img alt="Silence-gated 100 ms live dictation pipeline" src="assets/dataflow-light.svg" width="760">
</picture>
</div>

Live dictation is governed by `LiveStream` ([`src/core/stream.hpp`](src/core/stream.hpp)), a pure C++17 value-type finite state machine with zero locks, zero polling timers, and zero synthetic Backspace emission. Audio arrives at `16 kHz` through an 80 Hz second-order Butterworth high-pass filter into a wait-free single-producer/single-consumer ring (`SpscQueue`), waking the inference loop only when a full `100 ms` hop is ready. Every window is evaluated against a local `90 Hz` first-difference speech-band energy detector (`-60 dBFS` floor, rejecting 50/60 Hz mains hum and sub-20 ms mechanical clicks) paired with an asymmetric adaptive room-noise floor that decays immediately when a transient ends but rises by at most `+0.8 dB/s`, preventing soft speech onsets from being absorbed into ambient fan noise.

As someone speaks and pauses, `LiveStream` transitions cleanly across five phases (`listening`, `speech`, `paused`, `settled`, and `idle`). During active speech, `LocalAgreement-2` commits words monotonically once two consecutive hypotheses agree outside a `240 ms` right-edge acoustic horizon (`120 ms` when consecutive words exceed `0.85` confidence), while timestamp-aligned quiet-point trimming bounds the rolling encoder window to `7.0 s` (`T = 112`, `8.8 s` ceiling). Once trailing silence crosses `150 ms` with agreed pending tokens, pre-pause ticks freeze immediately; at `300 ms` (`word_pause`), the final spoken word types while holding its sentence-ending period open; at `900 ms` (`utterance_pause`), terminal punctuation settles from the cached hypothesis without invoking the encoder; and at `1.6 s` (`compact_pause`), the window compacts to a `500 ms` pre-roll so silence consumes **0% Neural Engine duty cycle** indefinitely while the next syllable wakes transcription on its first audible hop. Meanwhile, the floating `300×38` Liquid Glass HUD renders a 20 Hz waveform tinted by geometric-mean pending confidence without ever shifting width on screen.

Running a 600-million-parameter Conformer reliably on M2, M4, and A16 Neural Engines requires respecting the hardware's binary16 fixed-point arithmetic ([`docs/ane-hardware.md`](docs/ane-hardware.md)). Naive FP16/INT8 export of Parakeet TDT hits the ANE `±32,768` accumulator ceiling in early Macaron feed-forward and BatchNorm-folded depthwise convolution channels, producing sticky `Inf` activations, while the hardware's native LUT approximation for SiLU/sigmoid (`~0.015` error) amplifies nearly `200×` through high-gain depthwise kernels. `ane-dictate` eliminates overflow algebraically through function-preserving Pre-LN column balancing, `1/8` depthwise convolution gauge scaling on high-L1 channels, peak-guarded LayerNorm reductions, selective FP16 outlier matrix promotion (`L0.att_out`, `L0..L2.pw2`), and exact `0.5·tanh(0.5·x) + 0.5` gates.

For 4-bit CoreML deployment ([`docs/weight-optimization.md`](docs/weight-optimization.md)), `ane-weights` combines 2-Pass Alternating Centroid-GPTQ Non-STE Hybrid Q4 palettization with closed-form orthogonal BOS-subspace programming of the FP16 TDT joint head (`program_tdt_head_bos_shield`). By projecting a `+0.874`-nat `<blank>` shield strictly onto the cold beginning-of-stream predictor direction (`< 0.020` nats perturbation on active lexical tails — `43×` selectivity) alongside terminal `.?!` calibration, `parakeet-coreml:q4` achieves `100.0%` technical-term recall and `0.00%` quiet-dropoff WER in half the memory of Q8. On the CPU side, the stateful LSTM predictor and joint network execute entirely in P-core L2 cache via per-row symmetric INT8 NEON `vdotq_s32` dot products (`1–2.6 ms` total decode time), fused with a zero-allocation flat Aho-Corasick BPE trie ([`src/asr/parakeet/hotwords.hpp`](src/asr/parakeet/hotwords.hpp)) whose `-6.0` / `-8.0` logit blank plausibility gates boost custom vocabulary only when acoustically supported.

## Architecture

<div align="center">
<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/architecture-dark.svg">
  <source media="(prefers-color-scheme: light)" srcset="assets/architecture-light.svg">
  <img alt="Enforced physical-border downward CMake module DAG" src="assets/architecture-light.svg" width="760">
</picture>
</div>

The codebase is partitioned along physical operating-system, accelerator, and ABI boundaries into a strict downward directed acyclic graph of static libraries, mechanically enforced on every commit by [`CODING_RULES.md`](CODING_RULES.md) and [`tests/python/test_coding_rules.py`](tests/python/test_coding_rules.py). No mutexes, condition variables, or blocking semaphores appear anywhere in `src/`, `tools/`, or `tests/`; cross-thread communication uses wait-free SPSC rings and single-owner `kqueue` or serial dispatch loops, and all Neural Engine `IOSurface` transfers operate on validated planar `(1, C, 1, T)` IEEE binary16 buffers.

| Layer | CMake Target | Responsibility | External Dependencies |
|---|---|---|---|
| `src/cli/` | `ane-dictate` | CLI argument parsing, Hugging Face checkpoint fetcher, composition root | Foundation (URLSession) |
| `src/daemon/` | `dictate_daemon` | `AF_UNIX` line protocol, `kqueue` reactor, pure `SessionFsm`, live loop | POSIX sockets / `kqueue` |
| `src/platform/` | `dictate_platform` | CoreAudio 16 kHz capture, `CGEventTap` hotkeys & Unicode typing, AppKit HUD | AppKit, AudioToolbox |
| `src/asr/` | `dictate_asr` | `Transcriber` facade and quiet-point long-audio chunker | — |
| `src/asr/parakeet/`, `whistle/` | `dictate_parakeet_{core,ane,coreml,mlx}`, `dictate_whistle` | Shared mel STFT, TDT decoder & BPE hotword trie; raw MIL ANE, CoreML ANE, MLX GPU, and Whistle runtimes | `ane-native`, CoreML, MLX, Accelerate |
| `src/asr/int8_gemv.*` | `dictate_int8` | 8-row NEON SDOT (`vdotq_s32`) symmetric INT8 matrix-vector engine | Accelerate / ARM NEON |
| `src/ane/` | `dictate_ane_{io,ir}` | Portable NEON binary16 conversions, `SafetensorsFile`, `MILBlob v2`, MIL 1.3 IR | C++17 stdlib + NEON |
| `src/core/` | `dictate_core` | Domain types, WAV/90 Hz VAD, `SpscQueue`, `SampleWindow`, `LiveStream` FSM | C++17 standard library only |

Offline weight inspection, algebraic gauge balancing, GPTQ palettization, raw TDT head programming, acoustic probing, and disturbed-speech evaluation live in [`python/ane_weights/`](python/ane_weights/README.md) and [`export/`](export/parakeet_coreml.py), never inside the runtime daemon. Deeper subsystem invariants are documented in [`CODING_RULES.md`](CODING_RULES.md), [`src/core/README.md`](src/core/README.md), [`src/ane/README.md`](src/ane/README.md), [`src/asr/README.md`](src/asr/README.md), [`src/daemon/README.md`](src/daemon/README.md), [`bench/README.md`](bench/README.md), [`docs/ane-hardware.md`](docs/ane-hardware.md), and [`docs/weight-optimization.md`](docs/weight-optimization.md).

## Configuration & CLI

Runtime behavior is controlled via command-line flags, `ANE_DICTATE_*` environment variables, or an optional `~/.config/ane-dictate/config` file (CLI flags take highest precedence, followed by environment variables, config file, and built-in defaults):

```ini
backend     = parakeet-ane                       # parakeet-ane (default) | parakeet-coreml | parakeet-mlx | whistle
precision   = q8                                 # q8 (default) | q4 (parakeet-coreml & parakeet-mlx)
lang        = auto                               # auto | en | de | fr | es | it | nl | pl
vocab       = ~/.config/ane-dictate/vocab.json   # auto-discovered in $XDG_CONFIG_HOME or ~/.config/ane-dictate/vocab.{json,txt}
hotkey      = true                               # true | false
max_minutes = 0                                  # auto-stop ceiling for unattended live sessions; 0 = unlimited
```

Beyond live cursor dictation, `ane-dictate transcribe` decodes WAV, M4A, MP3, FLAC, CAF, and AIFF recordings of arbitrary duration directly through Core Audio without `ffmpeg`, streaming quiet-point chunks in bounded memory (`45 minutes` of audio uses the resident footprint of `3 minutes`) and writing plain text, `srt`, `vtt`, `json` (with word-level timestamps and confidences), or `md`:

```sh
ane-dictate serve [--backend B] [--precision P] [--model DIR] [--socket PATH] [--lang LANG] [--vocab PATH] [--no-hotkey]
ane-dictate download [--stock] [--model DIR] | doctor | start | stop [--lang LANG] | abort | status | reload-vocab [--vocab PATH]
ane-dictate transcribe [--format txt|srt|vtt|json|md] [--output FILE | --output-dir DIR] [--recursive] FILE-OR-DIR...
```

<details>
<summary><strong>CoreML ANE Export (<code>parakeet-coreml</code>), Whistle Export &amp; Unix Socket IPC</strong></summary>

[`export/parakeet_coreml.py`](export/parakeet_coreml.py) exports `encoder.mlmodelc` (enumerated `T = 32` and `T = 112` shapes sharing a single weight blob on disk, or `--buckets separate` for fixed-shape `encoder_t32.mlmodelc` / `encoder_t112.mlmodelc`), `cpu_head.safetensors` (`FP16`), and `plan_report.json` into `~/Library/Application Support/ane-dictate/parakeet/coreml_<precision>`. Pre-exported Stage 0/1/4/5 `coreml_q4` and `coreml_q8` bundles are also published at [`avion23/parakeet-tdt-0.6b-v3-ane`](https://huggingface.co/avion23/parakeet-tdt-0.6b-v3-ane):

```sh
ane-dictate download
uv run --python 3.12 --script export/parakeet_coreml.py --precision q4   # or q8
ane-dictate serve --backend parakeet-coreml --precision q4
```

To export the 80M-parameter Whistle 7-language backend instead:

```sh
uv run --script "$(brew --prefix)/share/ane-dictate/export/whistle/export.py" --download \
  --out "$HOME/Library/Application Support/ane-dictate/model"
ane-dictate serve --backend whistle
```

External tools can script the running daemon over its same-UID (`0600`, `getpeereid`-verified) Unix domain socket at `$TMPDIR/ane-dictate.sock` using newline-terminated commands (`START`, `STOP [lang]`, `ABORT`, `STATUS`, `RELOAD_VOCAB [path]`, `TRANSCRIBE /abs/path.wav [lang]`), receiving `OK [payload]` or `ERR message`. Service logs stream to `$(brew --prefix)/var/log/ane-dictate.log`.

</details>

<details>
<summary><strong>Build from Source &amp; Verification Suite</strong></summary>

Building from source requires Apple silicon macOS, Xcode Command Line Tools, CMake ≥ 3.28, and optional `brew install mlx` (pass `-DANE_DICTATE_MLX=OFF` for a pure ANE/CoreML build). Upstream [`paoloanzn/ane-native`](https://github.com/paoloanzn/ane-native) is pinned at `v0.2.0` (`dccd647`).

```sh
cmake --preset default && cmake --build --preset default -j
ctest --preset default --output-on-failure             # runs unit, coding_rules, integration, and python suites
cmake --preset tsan && cmake --build --preset tsan -j  # ThreadSanitizer verification in build-tsan/
ctest --preset tsan -L unit --output-on-failure
uv run ruff check python tests bench export tools
```

</details>

## Acknowledgments & License

The Neural Engine binary16 arithmetic guards, M2+ fixed-point oracle tests, and hardware reference in [`docs/ane-hardware.md`](docs/ane-hardware.md) build upon the reverse-engineering research of **José Ignacio Naranjo** ([*Rebuilding the M2 Neural Engine's Arithmetic on a $25 FPGA*](https://joseignacio.vercel.app/m2-neural-engine-fpga), [`123-code/Apple-Neural-Engine`](https://github.com/123-code/Apple-Neural-Engine)), **Spencer H. Bryngelson** ([*Apple Neural Engine: Architecture, Programming, and Performance*](https://arxiv.org/abs/2606.22283)), and **Paolo Anzini** ([`paoloanzn/ane-native`](https://github.com/paoloanzn/ane-native)).

Released under the [Apache-2.0 License](LICENSE). Model weights (`avion23/parakeet-tdt-0.6b-v3-ane`, derived under **CC-BY-4.0** from NVIDIA Corporation's [`nvidia/parakeet-tdt-0.6b-v3`](https://huggingface.co/nvidia/parakeet-tdt-0.6b-v3) via `mlx-community/parakeet-tdt-0.6b-v3`, and `Cactus-Compute/whistle`) are fetched separately under their respective upstream licenses.
