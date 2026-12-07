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
  <a href="docs/ane-hardware.md">ANE Hardware</a> ·
  <a href="docs/weight-optimization.md">Weight Optimization</a> ·
  <a href="#configuration">Configuration</a>
</p>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/hud-preview-dark.svg">
  <source media="(prefers-color-scheme: light)" srcset="assets/hud-preview-light.svg">
  <img alt="ane-dictate floating Liquid Glass HUD preview" src="assets/hud-preview-light.svg" width="640">
</picture>

</div>

---

Native C++ macOS live-dictation daemon (`~640 KB`) running **Parakeet TDT 0.6B v3** (25 European languages) at **0% Metal GPU** (leaving your GPU free for local LLMs) via **raw MIL ANE** (`parakeet-ane`, default) or **CoreML ANE** (`parakeet-coreml`, App-Store/iOS-compatible `100%` ANE scheduling with `~88–107 ms` warm boot & `~143 MB` RSS), plus optional **MLX GPU** (`parakeet-mlx`) and **Whistle 80M ANE** (`whistle`) backends. The proprietary App Store iOS host app and multilingual Bayesian keyboard (**Silba**) live in the separate private companion repository `ane-dictate-ios`, which consumes this repository as a git submodule.

## Quickstart

```sh
brew tap avion23/ane-dictate https://github.com/avion23/ane-dictate
brew install avion23/ane-dictate/ane-dictate
ane-dictate download                     # fetches the ANE-tuned Parakeet TDT 0.6B v3 (avion23/parakeet-tdt-0.6b-v3-ane; pass --stock for upstream)
brew services start ane-dictate
ane-dictate doctor
```

1. Allow `ane-dictate` in **System Settings → Privacy & Security → Accessibility** (`ane-dictate doctor` confirms when hotkeys attach).
2. Press **F18** or **Ctrl+Cmd+D** to toggle dictation; **Escape** cancels. Until Accessibility is granted, a Carbon `RegisterEventHotKey` fallback keeps F18 / Ctrl+Cmd+D starting and stopping the recording, but macOS drops the typed text and Escape is not captured; the daemon switches to the full event tap by itself once the grant lands.
3. Optional — remap the MacBook dictation key to F18 (until reboot):
   ```sh
   python3 "$(brew --prefix)/share/ane-dictate/scripts/keymap.py" apply
   ```

<details>
<summary><strong>Keep Accessibility permission across Homebrew upgrades</strong></summary>

macOS TCC ties the grant to the binary's code signature, and the ad-hoc signature changes with every build. [`scripts/sign_local.sh`](scripts/sign_local.sh) signs the installed binary with one local self-signed Code Signing identity (`ane-dictate Local Signer`, identifier `io.github.avion23.ane-dictate`) so the grant carries over:

```sh
"$(brew --prefix)/share/ane-dictate/scripts/sign_local.sh" --init   # once: creates the identity in the login keychain, then signs
brew services restart ane-dictate                                  # then grant Accessibility one last time
```

After every `brew upgrade ane-dictate`, re-run the script without `--init` and restart the service; Homebrew's post-install phase runs with an isolated `HOME` and cannot reach the login keychain, so the formula does not sign for you. An optional `BINARY_PATH` argument signs another binary, and `ANE_DICTATE_SIGN_IDENTITY` / `ANE_DICTATE_KEYCHAIN` select another identity or keychain.

</details>

## Benchmarks

<div align="center">
<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/benchmarks-dark.svg">
  <source media="(prefers-color-scheme: light)" srcset="assets/benchmarks-light.svg">
  <img alt="Apple M4 Max end-to-end latency benchmark chart" src="assets/benchmarks-light.svg" width="760">
</picture>
</div>

**Apple M4 Max — Post-edit ANE backends** ([`bench/latency.py`](bench/latency.py) median of warm runs on `short_en` `5.6 s` / `long_en` `17.9 s`, and [`ane-weights eval quality`](python/ane_weights/eval/quality.py) live/batch disturbed speech WER; `parakeet-coreml` schedules `1,729/1,729` ANE ops with Stage 0 + Stage 1 (`algebraic_gauges_only`) + Stage 4 + Stage 5 (`ane_ste_distill` Stage 2 rolled back in Stage 3), `--fast-ane` `ln_guard=all`, or `2,093/2,093` standard `tanh` ops via `MLComputePlan`):

| Backend | `short_en` (5.6 s) | `long_en` (17.9 s) | Boot | RSS | Live WER (Overall / Norm) | Live Lag (mean / p90) | NonSpeech | GPU |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| **`parakeet-coreml` `q4`** *(2-Pass Hybrid Q4 + BOS-Shield F16 Head, default)* | 🟢 **17.40 ms** | 🟢 **59.50 ms** | 🟢 **82–106 ms** *(warm)* | 🟢 **152–161 MB** | 🟢 **2.79% / 2.17%** *(batch **2.17% / 1.55%**)* | **443 / 760 ms** | `0` | 🟢 **0%** |
| **`parakeet-ane` `q8`** *(direct MIL)* | 🟢 **16.50 ms** | **57.10 ms** | 🟡 12.1–12.3 s | 1.42 GB | 🟢 **2.01% / 1.39%** | **467 / 700 ms** | `0` | 🟢 **0%** |

*(`parakeet-coreml:q4` combines 2-Pass Alternating Centroid-GPTQ Non-STE Hybrid Q4, closed-form orthogonal BOS-subspace TDT head programming (`program_tdt_head_bos_shield`: `+0.874` nats blank shield on cold BOS vs `+0.020` nats on open lexical utterance tails, `43×` selectivity, plus terminal `.?!` calibration), 8-row NEON SDOT, and contiguous `Fp16Backing`—achieving **`100.00%` batch & live `TechRec`**, **`66.7` live `PunctF1`**, and **`0.00%` `quiet_dropoff` WER** with zero silent Q8 fallback.)*

**Physical iPhone & Multilingual / Custom-Vocab Benchmarks** ([`iphone_bench_rpc.py`](https://github.com/avion23/ane-dictate-ios/blob/main/scripts/iphone_bench_rpc.py), [`ane-weights eval multilingual`](python/ane_weights/eval/multilingual.py)):

- **iPhone 14 Pro Max (`A16 ANE`, Hybrid Q4 CoreML `2,089 / 2,089` `100%` ANE on 16 cores):**
  - **Batch (`clean_sample_en`, `5.855 s`):** wall `p50 26.3 ms` / `p90 27.5 ms` (`4.5 ms` frontend, `18.6 ms` encoder, `2.5 ms` decoder), **`220.59× RTFx`** (`235.57×` at `-50 dBFS` quiet, `234.44×` at `12 dB` SNR, `237.09×` at `-1 dBFS` loud), `0.0%` normalized WER across all 4 conditions, `0/0` non-speech insertions, `151 MB` loaded / `172 MB` peak footprint.
  - **Streaming E2E (`100 ms` ticks):** `clean_sample_en` tick `p50 24.0 ms` / `p90 28.3 ms`, encoder `p50 18.0 ms` / `p95 24.2 ms`, decoder `2.18 ms`, **`stop_ms / last_word_lag_ms 24.8 ms`**, `159 ms` cold load / `111 ms` warm reload, `172 MB` peak RSS, `RTFx 4.32`; `pause_resume_en` (`14.21 s`, `+2.5 s` silence + repeat) encoder `p50 18.0 ms` / `p95 18.4 ms`, decoder `2.13 ms`, **`0.16 ms` stop lag**, `RTFx 5.36` (`143` ticks), `0.0%` normalized WER.
- **Multilingual `eval multilingual` live WER% (`parakeet-coreml:q4`):** `en` **`0.0%`**, `fr` **`5.26%`**, `es` **`5.26%`**, `de` **`10.34%`** (**`6/6` (`100%`) German `"um"`/`"er"` retention** via `has_german_or_dutch_markers`, improved from `31.03%` / `0/6`), `it` **`11.76%`**, `nl` **`12.50%`** (`6.25%` batch), `de_en_codeswitch` **`27.78%`** (improved from `38.89%`).
- **Domain jargon shallow fusion (`--vocab`):** raises domain jargon recall from `25.0%` (`4/16`) → **`81.25%` (`13/16`) batch** (`norm_wer 52.38% -> 19.05%`) and `25.0%` → **`75.0%` (`12/16`) live** (`norm_wer 59.52% -> 30.95%`), with `0` clean control transcripts changed and `0` silence insertions; on the `34`-clip `eval quality` suite the loaded vocabulary costs `+1` normalized word error in each mode (`10 -> 11` batch, `8 -> 9` live of `646` words). See [Weight Optimization §4](docs/weight-optimization.md#4-runtime-hotword-shallow-fusion--offline-vocabulary-learning).

**Cross-backend `bench/latency.py` baseline** (median of 10 warm runs on `1.3 s` / `7.4 s` / `20.9 s` clips, **100% token parity** with `parakeet-mlx`; Python `parakeet-mlx` takes 🔴 `99.1 ms` on `7.4 s`; `eval quality` WER not measured on these baseline rows):

| Backend | `1.3 s` | `7.4 s` | `20.9 s` | Boot | Peak RAM | GPU |
|---|---:|---:|---:|---:|---:|---|
| **`parakeet-ane` `q8`** *(default)* | 🟢 **8.9 ms** | 🔵 **20.5 ms** | 🟡 **61.4 ms** | 🟡 9.1 s | 1.26 GB | 🟢 **0%** |
| `parakeet-mlx` `q8` | 🟢 9.7 ms | 🔵 20.3 ms | 🟡 53.4 ms | 🟢 0.29 s | 1.26 GB | Metal |
| `whistle` *(7 langs)* | 🟢 6.8 ms | 🟢 17.1 ms | 🟡 58.5 ms | 🔴 17.8 s | 245 MB | 🟢 **0%** |

<details>
<summary><strong>Reproduce &amp; per-language baseline breakdown (EN / DE / FR / room noise)</strong></summary>

```sh
python3 bench/latency.py --backend parakeet-ane --precision q8
python3 bench/latency.py --backend parakeet-coreml --precision q8
python3 bench/latency.py --backend parakeet-coreml --precision q4
python3 bench/latency.py --backend parakeet-mlx --precision q8
python3 bench/latency.py --backend whistle

# Record a run, then gate a later one on it (exit 1 if a clip's median total is more than 10% slower):
python3 bench/latency.py --json baseline.json
python3 bench/latency.py --baseline baseline.json --max-regression-pct 10

# Disturbed & live-streaming WER suite (requires `cmake --build build --target eval-stream`):
uv run ane-weights eval quality \
  --configs parakeet-ane:q8:batch parakeet-ane:q8:live parakeet-coreml:q8:batch parakeet-coreml:q8:live parakeet-coreml:q4:batch
```

Baseline `bench/latency.py` per-language breakdown:

| Backend | `say_en` (7.4 s) | `say_de` (5.2 s) | `say_fr` (4.7 s) | Noise (-46 dBFS) |
|---|---:|---:|---:|---|
| **`parakeet-ane` `q8`** | **20.5 ms** (`12.8` ANE + `7.6` CPU) | **18.0 ms** (`12.8` ANE + `5.4` CPU) | **18.1 ms** (`12.8` ANE + `5.3` CPU) | Empty |
| `parakeet-mlx` `q8` | 20.3 ms (`16.8` GPU + `3.4` CPU) | 18.5 ms (`16.1` GPU + `2.4` CPU) | 15.9 ms (`12.8` GPU + `3.0` CPU) | Empty |
| `whistle` | 17.1 ms (`3.0` ANE + `14.1` CPU) | 19.1 ms (`3.0` ANE + `16.1` CPU) | 16.7 ms (`3.0` ANE + `13.6` CPU) | `"Thank you."` |

</details>

## Architecture

<div align="center">
<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/dataflow-dark.svg">
  <source media="(prefers-color-scheme: light)" srcset="assets/dataflow-light.svg">
  <img alt="Live dictation 100 ms streaming data flow" src="assets/dataflow-light.svg" width="760">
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

### Layer boundaries

Each row is one CMake static library and may include only the rows below it (`ane-dictate` → `dictate_daemon` → `dictate_asr` / `dictate_platform` → backends → `dictate_core`):

| Path | Target | Owns | External dependencies |
|---|---|---|---|
| `src/cli/` | `ane-dictate` | Argument parsing, model download, composition root | — |
| `src/daemon/` | `dictate_daemon` | Socket line protocol, kqueue reactor, live-dictation loop | — |
| `src/platform/` | `dictate_platform` | CoreAudio recorder, CGEventTap hotkeys and typing, AppKit HUD | AppKit, AudioToolbox; no ML |
| `src/asr/transcriber.*` | `dictate_asr` | Backend factory and quiet-point chunking; the only ASR header the daemon includes | — |
| `src/asr/parakeet/`, `src/asr/whistle/` | `dictate_parakeet_{core,ane,coreml,mlx}`, `dictate_whistle` | One encoder runtime each over the shared mel frontend and INT8 decoder | `ane-native`, CoreML, MLX, Accelerate |
| `src/asr/int8_gemv.*` | `dictate_int8` | NEON SDOT INT8 GEMV | Accelerate |
| `src/core/` | `dictate_core` | Types, WAV/VAD, config, `LiveStream` state machine | C++ standard library only |

`python/ane_weights/` (weight analysis, corpora and evaluation suites, installed as `ane-weights`), `export/` (self-contained `uv run --script` exporters: `export/whistle/` and `export/parakeet_coreml.py`), `bench/latency.py` (standard-library daemon benchmark, also `ane-weights bench`), `tools/eval_stream.cpp` (the `eval-stream` binary the evaluation suites score) and `scripts/` (`keymap.py`, `sign_local.sh`) are offline tooling and never run inside the daemon. `tests/unit/*.cpp` each link only the library under test (CTest label `unit`); `tests/integration/` drives the built binaries (`integration`, plus `model` where a downloaded model is needed); `tests/python/` covers the tooling (`python`), with real-audio cases reading `tests/fixtures/sample_en.wav`.

`ane-dictate-ios` (**Silba**) compiles `src/core/{audio_io,stream}.cpp`, `src/asr/int8_gemv.cpp`, `src/asr/transcriber.cpp` and the `parakeet/{safetensors,frontend,tdt_decoder,hotwords,common,parakeet_coreml}` sources with `ANE_DICTATE_COREML_ONLY=1` (compiling private-ANE, MLX and Whistle backends out of `transcriber.cpp`), pairing this streaming ASR engine with a `100%`-ANE SFT-trained neural touch decoder (`SilbaTouchHot.mlmodelc`, `475/475` ANE ops, `0.56 ms` p50), calibrated 2D Student-t keystroke geometry, and 100%-local GDPR-clean dictation rewrite modes (`Verbatim`, `Clean` with spoken self-correction, `Structured` bullet lists). Those shared C++ files must stay free of macOS-only APIs.

### Architecture & Component Docs (What / Why / How / Constraints)

| Component | Guide |
|---|---|
| Systems & Data-Oriented Coding Rules | [`CODING_RULES.md`](CODING_RULES.md) |
| Core Streaming & Audio Primitives | [`src/core/README.md`](src/core/README.md) |
| ANE Binary16, `SafetensorsFile`, `MILBlob v2` & MIL 1.3 IR | [`src/ane/README.md`](src/ane/README.md) |
| ASR Backends & NEON INT8 Decoder | [`src/asr/README.md`](src/asr/README.md) |
| Daemon, `DaemonSessionFSM` & Unix Socket IPC | [`src/daemon/README.md`](src/daemon/README.md) |
| Weight Optimization, GPTQ & CoreML Export | [`python/ane_weights/README.md`](python/ane_weights/README.md) · [`docs/weight-optimization.md`](docs/weight-optimization.md) · [`docs/ane-hardware.md`](docs/ane-hardware.md) |
| Latency, WER & Memory Benchmarks | [`bench/README.md`](bench/README.md) |

## Design & Trade-offs

- **Raw MIL ANE default (`parakeet-ane`) vs MLX GPU (`parakeet-mlx`):** Compiles all 24 FastConformer layers + `joint.enc` directly from `model.safetensors` (`pread`, zero 2.5 GB mmap RSS) into one MILBlob v2 W8A16/FP16 (`constexpr_blockwise_shift_scale` with outlier FP16 promotion) session with pre-folded `linear_pos`, folded BatchNorm/Macaron scales, and transpose-free `[1, H, D, T]` attention. Pays `~9–12 s` once at daemon boot so inference runs at **0% GPU**; pass `--backend parakeet-mlx` for `0.3 s` cold one-shot CLI runs.
- **`parakeet-coreml` (`CoreML.framework`):** Compiles the same 24-layer FastConformer + `joint.enc` graph (`100%` ANE ops: `1,729/1,729` with Stage 0/1/4/5 `--fast-ane` `ln_guard=all`, or `2,093/2,093` standard `tanh` via `MLComputePlan`) with App-Store-safe public APIs (`MLComputeUnitsCPUAndNeuralEngine`), cutting memory footprint to `~141–145 MB` RSS (`88–107 ms` warm boot for `q8`, `143–145 MB` / `84–102 ms` warm boot with `q4` 4-bit palettized weights) and sharing the C++ frontend, NEON INT8 TDT decoder, custom vocabulary engine, and streaming core with `parakeet-ane` and `ane-dictate-ios`.
- **Two ANE buckets (`T=32`, `T=112`) + `8.8 s` chunking:** Shares one weight blob (`6.5 ms` / `12.8 ms`), covers the bounded `7.0 s` live window in one pass, and avoids the `T=264` ANE throughput cliff.
- **M2/M4 ANE Hardware Numerics Hardening ([`docs/ane-hardware.md`](docs/ane-hardware.md)):** Protects both `parakeet-ane` and `parakeet-coreml` from the ANE `±32,768` fixed-point accumulator & Q8 pre-scale sticky-`Inf` cliff via peak-guarded `layer_norm`, FP16 promotion of `L0.att_out`, `L0..L2.pw2`, and `>4%` outlier matrices, algebraic `1/8` `dw_conv` scaling (`×8` post-conv on `L1 > 128` BatchNorm-folded channels), and `0.5·tanh(0.5·x)+0.5` (replacing native MIL SiLU/sigmoid whose `~0.015` error amplifies `~200×` through BatchNorm-folded depthwise convs).
- **Custom Vocabulary Shallow Fusion & Offline Learner ([`src/asr/parakeet/hotwords.hpp`](src/asr/parakeet/hotwords.hpp), [`vocab_learn.py`](python/ane_weights/vocab_learn.py)):** Compiles user `vocab.{json,txt}` hotwords into a zero-allocation flat Aho-Corasick BPE trie in C++ (`-6.0` / `-8.0` logit blank acoustic-plausibility gates so non-speech/clean audio never hallucinates forced jargon) plus canonical `spoken -> replacement` post-normalization (`RELOAD_VOCAB` / `ane-dictate reload-vocab` for live reload without restarting the daemon). `ane-weights vocab learn` mines candidate hotwords and corrections offline from transcripts (`heuristic` / `claude` / `ollama` / `auto`).
- **Unified Audio Constants ([`src/core/audio_constants.hpp`](src/core/audio_constants.hpp)) & Event-Driven Runtime:** Single source of truth for `16 kHz`, `100 ms` tick (`LiveStream::next_tick_sample`), `-60 dBFS` `speech_gate_rms`, and `60 s` `window_cap_samples` shared by macOS and iOS; event-driven `CFRunLoopRun()` + distributed AX notifications for hotkeys (no 250 ms polling).
- **CPU P-core L2 INT8 decoders ([`src/asr/int8_gemv.cpp`](src/asr/int8_gemv.cpp)):** Autoregressive decoding is tiny GEMVs where GPU sync dominates; per-row symmetric INT8 (`12–18 MB` in P-core L2) via NEON SDOT (`vdotq_s32`) + GCD cuts decode **3.6×** (Parakeet) and **1.8×** (Whistle).
- **Context-preserving `LiveStream` + fixed `300×38` Liquid Glass HUD:** Never sends synthetic Backspaces (safe in terminals/Vim) and never touches the clipboard. A `-60 dBFS` speech-band VAD (`~90 Hz` crossover, 3 active 20 ms frames in 70 ms), paired with an adaptive noise floor (decaying continuously toward the last `200 ms`, rise capped at `10%/s` so soft speech onsets after long pauses are never absorbed, and recognizing tails within `1.5×` the floor as pauses), drops silence/pause ANE duty cycle to `0%` in quiet and noisy rooms alike; the last word before a pause is typed after `300 ms`, its period after `900 ms` (with an automatic final ASR pass when `open_tail` still owes terminal `.?!` punctuation at stop), and a pause of `1.6 s` starts an empty window so resumed speech never waits on a stale one. The live thread sleeps until the microphone has delivered the next `100 ms` (no polling), while cosine right-taper + `240 ms` time-horizon holdback (`120 ms` for high-confidence `≥ 0.85` words, `active_agreement = 2`), `TimedWords`-aligned `finish_with`, and `80 ms`-slack inter-word quiet-point trimming prevent cut-syllable hallucinations and long-window growth. Committed + pending words scroll smoothly inside a zero-layout-shift `300×38` HUD capsule.
- **`ane_weights` Python toolkit ([`pyproject.toml`](pyproject.toml), [`python/ane_weights/`](python/ane_weights/__init__.py), [`docs/weight-optimization.md`](docs/weight-optimization.md)):** Weight-space inspection, raw TDT head programming (`raw-weights`, `program_tdt_head_bos_shield`), CMA-ES refinement (`cma-es`), acoustic probing, Jacobian Lens, M2 ANE fixed-point simulation, and the Stage 0–5 optimization pipeline via `uv run ane-weights` (`inspect`, `stats`, `audit-ane`, `prior-audit`, `probe-sounds`, `jlens`, `fix`, `raw-weights`, `cma-es`, `diff`, `verify`, `pipeline`, `vocab learn`, `tts-corpus`, `eval quality` / `closed-loop` / `multilingual`, `bench`). `ane-weights stats --model DIR [--no-svd] [--json OUT]` reports per-matrix bias, kurtosis, Gini, row/column norm spread, sparsity and effective rank plus joint softmax-head health; `fix --balance-pre-ln` / `--center-softmax` apply the function-preserving Pre-LN column and joint softmax-nullspace gauges.

## Configuration

Optional `~/.config/ane-dictate/config` (precedence: CLI > `ANE_DICTATE_*` env > config > defaults; restart with `brew services restart ane-dictate`):

```ini
backend   = parakeet-ane   # parakeet-ane (default) | parakeet-coreml | parakeet-mlx | whistle
precision = q8             # q8 (default) | q4 (parakeet-coreml & parakeet-mlx)
lang      = auto           # auto | en | de | fr | es | it | nl | pl
vocab     = ~/.config/ane-dictate/vocab.json   # auto-discovered in $XDG_CONFIG_HOME or ~/.config/ane-dictate/vocab.{json,txt}
hotkey    = true           # true | false
max_minutes = 0            # live dictation stops itself after this many minutes; 0 (default) = never
```

```sh
ane-dictate serve [--backend B] [--precision P] [--model DIR] [--socket PATH] [--lang LANG] [--vocab PATH] [--no-hotkey]
ane-dictate download [--stock] [--model DIR] | doctor [--socket PATH] | start | stop [--lang LANG] | abort | status | reload-vocab [--socket PATH] [--vocab PATH] | --version
ane-dictate transcribe [--backend B] [--precision P] [--model DIR] [--socket PATH] [--lang LANG] [--vocab PATH]
                       [--format txt|srt|vtt|json|md] [--output FILE | --output-dir DIR] [--recursive] [--quiet] FILE-OR-DIR...
```

`transcribe` reads WAV, M4A, MP3, FLAC, CAF and AIFF through Core Audio (no ffmpeg), of any length: a recording is decoded and transcribed piece by piece, so 45 minutes take the memory of 3. A directory stands for the audio files in it, with `--recursive` for those below it too. The transcript goes to standard output, progress to standard error; `--output-dir` writes one document per recording, mirroring directories.

```sh
ane-dictate transcribe memo.m4a                                   # the text, on one line
ane-dictate transcribe --format srt -o talk.srt talk.mp3          # subtitles
ane-dictate transcribe --format json interview.flac | jq .text    # words with timestamps and confidence
ane-dictate transcribe -r --format md --output-dir notes/ ~/Recordings
```

Logs: `$(brew --prefix)/var/log/ane-dictate.log`.

<details>
<summary><strong>Unix Socket Protocol</strong></summary>

Line protocol on `$TMPDIR/ane-dictate.sock` (`0600`, same-UID via `getpeereid`), replying `OK [text]` or `ERR message`: `START`, `STOP [lang]`, `ABORT`, `STATUS`, `RELOAD_VOCAB [path]`, `TRANSCRIBE /abs/path.wav [lang]`.

</details>

<details>
<summary><strong>Optional CoreML ANE Export (<code>parakeet-coreml</code>)</strong></summary>

Exports `encoder.mlmodelc`, `cpu_head.safetensors`, and `plan_report.json` (`1,766/1,766` ANE ops with Stage 0 + Stage 1 (`algebraic_gauges_only`) + Stage 4 + Stage 5 (`ane_ste_distill` Stage 2 rolled back in Stage 3), `--fast-ane`, `ln_guard=all`, verified via `MLComputePlan`). The one encoder takes both window lengths (`T = 32` and `T = 112` as enumerated shapes of its single input), so the weights are on disk once: `666 MB` for `q8` instead of the `658 MB + 666 MB` of the fixed-shape pair `encoder_t32.mlmodelc` / `encoder_t112.mlmodelc`, which `--buckets separate` still writes (`1,729/1,729` ANE ops each) and the backend still loads. Bundles go into `~/Library/Application Support/ane-dictate/parakeet/coreml_<precision>` using [`export/parakeet_coreml.py`](export/parakeet_coreml.py) (pre-exported `coreml_q4` and `coreml_q8` `1,729`-op Stage 0/1/4/5 bundles are also hosted at [`avion23/parakeet-tdt-0.6b-v3-ane`](https://huggingface.co/avion23/parakeet-tdt-0.6b-v3-ane)):

```sh
ane-dictate download
uv run --python 3.12 --script export/parakeet_coreml.py --precision q8  # or q4
ane-dictate serve --backend parakeet-coreml --precision q8             # or --precision q4
```

`--fast-ane` on `parakeet_coreml.py` swaps the accurate `tanh`-based sigmoid/SiLU subgraphs for the native one-op ANE LUTs (`1,154/1,154` ANE ops when paired with `--guard-l0-only` on canonicalized/distilled checkpoints): fewer ops, and safe once BatchNorm-folded depthwise gauges are canonicalized (`balance_conv_bn_gauge`), though you should verify WER when testing custom checkpoints. `ANE_DICTATE_FAST_ANE=1` is the same opt-in for the `parakeet-ane` backend, read when the daemon compiles its graph.

The private `ane-dictate-ios` host app loads the same exported `coreml_<precision>` directory.

</details>

<details>
<summary><strong>Optional Whistle ANE Model Export</strong></summary>

```sh
uv run --script "$(brew --prefix)/share/ane-dictate/export/whistle/export.py" --download \
  --out "$HOME/Library/Application Support/ane-dictate/model"
ane-dictate serve --backend whistle
```

</details>

<details>
<summary><strong>Build from Source, Tests &amp; Upstream <code>ane-native</code></strong></summary>

Requires Apple silicon macOS, Xcode CLT, CMake ≥ 3.28, and optional `brew install mlx` (`-DANE_DICTATE_MLX=OFF` builds without MLX while keeping `parakeet-ane` default):

```sh
cmake --preset default && cmake --build --preset default -j
ctest --preset default --output-on-failure            # everything; -L unit | integration | python | model selects
cmake --preset tsan && cmake --build --preset tsan -j   # ThreadSanitizer build in build-tsan/
ctest --preset tsan -L unit --output-on-failure
```

`ctest -L python` runs `uv run pytest tests/python`; `uv run ruff check python tests bench export tools` lints the tooling.

Pins upstream [paoloanzn/ane-native](https://github.com/paoloanzn/ane-native) at `v0.2.0` (`dccd647`), the same release the Homebrew formula stages. Pass `-DANE_NATIVE_SOURCE_DIR=/path/to/ane-native` for offline builds.

</details>

## Acknowledgments

The ANE fixed-point safety guards, M2+ oracle tests, and hardware reference in [`docs/ane-hardware.md`](docs/ane-hardware.md) build directly on the ANE reverse-engineering work of:

- **José Ignacio Naranjo** — [*Rebuilding the M2 Neural Engine's Arithmetic on a $25 FPGA*](https://joseignacio.vercel.app/m2-neural-engine-fpga) and [`123-code/Apple-Neural-Engine`](https://github.com/123-code/Apple-Neural-Engine)
- **Spencer H. Bryngelson** — [*Apple Neural Engine: Architecture, Programming, and Performance* (`arXiv:2606.22283`)](https://arxiv.org/abs/2606.22283)
- **Paolo Anzini** — upstream [`paoloanzn/ane-native`](https://github.com/paoloanzn/ane-native) C++ wrapper for private ANE execution

## License

Apache-2.0. Model weights (`avion23/parakeet-tdt-0.6b-v3-ane`, derived under **CC-BY-4.0** from NVIDIA Corporation's [`nvidia/parakeet-tdt-0.6b-v3`](https://huggingface.co/nvidia/parakeet-tdt-0.6b-v3) via `mlx-community/parakeet-tdt-0.6b-v3`; and `Cactus-Compute/whistle`) are downloaded separately under their respective licenses with attribution and modification notices.
