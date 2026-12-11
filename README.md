<div align="center">

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/logo-dark.svg">
  <source media="(prefers-color-scheme: light)" srcset="assets/logo-light.svg">
  <img alt="ane-dictate — Native local live dictation for Apple silicon" src="assets/logo-light.svg" width="400">
</picture>

<br/>

[![Release](https://img.shields.io/github/v/tag/avion23/ane-dictate?label=version&style=flat-square&color=111827&labelColor=26282E)](https://github.com/avion23/ane-dictate/tags)
[![Platform](https://img.shields.io/badge/macOS-Apple%20silicon%20(arm64)-111827?style=flat-square&logo=apple&logoColor=white&labelColor=26282E)](#quickstart)
[![Language](https://img.shields.io/badge/C%2B%2B17-ObjC%2B%2B-111827?style=flat-square&labelColor=26282E)](#architecture)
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

Native C++17/ObjC++ macOS live-dictation daemon (`~1.2 MB`, `v0.10.0`) running **Cohere Transcribe 2.0** (`2.0B` 48-layer `3 × 16L` zero-copy stage-chained CoreML ANE & `2.0-nano` 24-layer CoreML ANE, Apache-2.0, 14 languages with native `<|clean|>` / `<|pnc|>` / `<|unklang|>` prompt control) and **Parakeet TDT 0.6B v3** (all 25 European languages via 30-language `LanguageMask`) at **0% Metal GPU** via **CoreML ANE** (`cohere-coreml` / `parakeet-coreml`, `100%` ANE scheduling) or **raw MIL ANE** (`parakeet-ane`), plus optional **MLX GPU** (`parakeet-mlx`) and **Whistle 80M ANE** (`whistle`). The proprietary iOS app and 7-language Bayesian keyboard (**Silba**, `ane-dictate-ios`) consumes this repository as a git submodule.

## Quickstart

```sh
brew tap avion23/ane-dictate https://github.com/avion23/ane-dictate
brew install avion23/ane-dictate/ane-dictate
ane-dictate download                     # fetches SHA-256-verified Parakeet CoreML Q4 (pass --backend parakeet-ane for raw safetensors)
brew services start ane-dictate
ane-dictate doctor
```

1. Allow `ane-dictate` in **System Settings → Privacy & Security → Accessibility** (`ane-dictate doctor` confirms hotkey attachment).
2. Press **F18** or **Ctrl+Cmd+D** to toggle dictation; **Escape** cancels. Before Accessibility is granted, a Carbon `RegisterEventHotKey` fallback starts/stops recording while macOS drops typed text; the daemon upgrades to the full event tap automatically once granted.
3. Optional — remap the MacBook dictation key to F18 (until reboot): `python3 "$(brew --prefix)/share/ane-dictate/scripts/keymap.py" apply`.

<details>
<summary><strong>Keep Accessibility permission across Homebrew upgrades</strong></summary>

macOS TCC ties Accessibility grants to the binary signature. [`scripts/sign_local.sh`](scripts/sign_local.sh) signs the binary with a persistent local self-signed identity (`ane-dictate Local Signer`, `io.github.avion23.ane-dictate`):

```sh
"$(brew --prefix)/share/ane-dictate/scripts/sign_local.sh" --init   # once: creates login-keychain identity & signs
brew services restart ane-dictate                                  # grant Accessibility once
```

Re-run `sign_local.sh` (without `--init`) and `brew services restart ane-dictate` after `brew upgrade ane-dictate`.

</details>

## Benchmarks

<div align="center">
<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/benchmarks-dark.svg">
  <source media="(prefers-color-scheme: light)" srcset="assets/benchmarks-light.svg">
  <img alt="Apple M4 Max end-to-end latency benchmark chart" src="assets/benchmarks-light.svg" width="760">
</picture>
</div>

**Apple M4 Max — ANE Backends** ([`bench/latency.py`](bench/latency.py) warm medians on `short_en` `5.6 s` / `long_en` `17.9 s`; [`ane-weights eval quality`](python/ane_weights/eval/quality.py) 34-clip disturbed & live-streaming speech WER):

| Backend (`sample_en` / `short_en` ~5.8 s) | Batch Total (`ANE` + `CPU`) | `long_en` (17.9 s) | Warm Boot | Peak Footprint | 7-Stratum OpenASR WER *(70-clip MDE)* | Live Lag (mean / p90) | NonSpeech | GPU |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| **`cohere-coreml` `2.0B q8`** *(48L `3 × 16L` 2-tier `FP16/Q8` ANE + 8L Matrix8, Mac optimal)* | **99.7 ms** *(37.3 + 59.2 ms)* | **290.5 ms** | **192 ms** | **282 MB** | **4.46%** *(67-clip SNR sweep, 1,301 w)* | **285 / 400 ms** | `0` | **0%** |
| **`cohere-coreml` `2.0B q4`** *(48L `3 × 16L` 3-tier `FP16/Q8/W4` ANE + 8L Matrix8, iOS optimal)* | **99.3 ms** *(37.5 + 58.4 ms)* | **295.2 ms** | **194 ms** | **287 MB** | **5.07%** *(67-clip SNR sweep, 1,301 w)* | — | `0` | **0%** |
| **`cohere-coreml` `Nano q4`** *(24L 3-tier `FP16/Q8/W4` ANE + 4L Matrix8)* | **43.0 ms** *(7.8 + 32.2 ms)* | **132.4 ms** | **89 ms** | **178 MB** | **6.38%** *(67-clip SNR sweep, 1,301 w)* | — | `0` | **0%** |
| **`cohere-coreml` `Nano q8`** *(24L ANE + 4L GQA INT8)* | **54.3 ms** *(17.6 + 32.1 ms)* | — | **237 ms** | ~520 MB | **5.00%** *(61/1,220; `?` F1 **94.1%**)* | **217 / 320 ms** | `0` | **0%** |
| **`parakeet-coreml` `q4`** *(3-Bucket Hybrid Q4 + Stock-GPTQ Head)* | **16.6–18.2 ms** | **52.10 ms** | **87–114 ms** | **164–174 MB** | **7.38%** *(90/1,220; `?` F1 90.9%)* | **324 / 580 ms** | `0` | **0%** |
| **`parakeet-ane` `q8`** *(direct MIL)* | **16.50 ms** | **57.10 ms** | 12.1–12.3 s *(cold)* | 1.42 GB | — | **467 / 700 ms** | `0` | **0%** |
| `parakeet-mlx` `q8` *(Metal GPU)* | 15.9–20.3 ms | 53.4 ms | 0.29 s | 1.26 GB | — | — | `0` | Metal |
| `whistle` *(80M ANE, 7 langs)* | 17.1 ms | 58.5 ms | 17.8 s | 245 MB | — | — | `"Thank you."` | **0%** |

- **Physical iPhone 14 Pro Max (`A16 ANE`, full 48-layer `Cohere Transcribe 2.0 2.0B Q4`, `1,275.6 MiB` `3 × 16L` zero-copy chained `encoder_s{0,1,2}_t112.mlmodelc` + `159.1 MiB` `cohere_cpu_head_v2` Matrix8, `5,439 / 5,439` `100%` ANE ops):** **`1.86 s` warm launch**, **`57.2 ms`** 48-layer ANE encoder pass, **`165.9 ms`** 8-layer Matrix8 decoder, **`235.2 ms`** warm batch total on `5.855 s` speech (**`24.9×` RTFx**, `0.0%` OpenASR WER), `0` Jetsam crashes across cold compile and warm relaunch (`0%` Metal GPU, sequential cold-compile stage release capping `ANECompilerService` well below iOS's XPC ceiling).

- **Physical iPhone 14 Pro Max (`A16 ANE`, 3-bucket `parakeet-coreml:q4`, `2,126/2,126` `100%` ANE ops on 16 cores):**
  - **Streaming (`80 ms` 1-frame ticks, `T in {32, 64, 112}`):** `clean_sample_en` **`18.1 ms` tick p50** / `24.2 ms` p90 (**`12.7 ms` encoder p50**, down `-26%` from `17.2 ms` single-bucket `T=112`; `2.1 ms` decoder, `4.78×` RTFx); `pause_resume_en` (`14.21 s`) **`18.6 ms` tick p50** / `26.3 ms` p90 (**`13.0 ms` encoder p50**, `1.9 ms` decoder, `5.49×` RTFx), `nominal` thermal state.
  - **Batch & Footprint:** `79.1 MB` loaded / `164.4 MB` steady inference `phys_footprint` (`190.5 MB` peak incl. `MLComputePlan`), `27.4–37.8 ms` p50 on `5.855 s` speech (`153.7–216.1×` RTFx), `17.7 ms` p50 on `1.5 s` `T=32` stress clip, `0.0%` normalized speech WER, `0/0` non-speech insertions.
- **Multilingual WER (`parakeet-coreml:q4`, batch / live, diacritic-preserving `norm_wer_pct`; [`ane-weights eval multilingual`](python/ane_weights/eval/multilingual.py), `4`–`6` sentences and `42`–`54` reference words per language so one word is `~2%`, measured 2026-12-08):** `en` **`0.0% / 0.0%`**, `de` **`5.88% / 5.88%`** (`6/6` German `"um"`/`"er"` retention), `fr` **`3.77% / 16.98%`**, `es` **`2.04% / 8.16%`**, `it` **`5.88% / 15.69%`**, `nl` **`1.85% / 11.11%`** (Dutch `"er"` retention `3/3` batch, `2/3` live), `de_en_codeswitch` **`27.78% / 38.89%`** (`18` words). The Hugging Face OpenASR-normalized `open_asr_wer_pct` (diacritics folded, comparable to `arXiv:2509.14128v2` Tables 11–13) differs only for `fr` (`3.51% / 15.79%`) and `nl` (`1.82% / 10.91%`); 95% Wilson intervals are `8`–`20` points wide at these sizes (`nl` batch `[0.33%, 9.77%]`), and `6` of the `10` non-English batch errors are number words written as digits (`um acht Uhr` → `um 8 Uhr`), which no multilingual normalizer folds. Spoken question-mark (`?`) recall **`16/16` (`100%`)** across WH, Yes/No, declarative, tag, DE, and ES questions in both batch and live.
- **Noise curve & statistical comparison (`ane-weights eval quality --snr-sweep`, `parakeet-coreml:q4`, `131` words per level, measured 2026-12-08):** normalized WER batch / live `0.00% / 0.00%` at `25 dB`, `0.76% / 3.05%` at `10 dB`, `3.05% / 7.63%` at `5 dB`, `12.21% / 22.14%` at `0 dB`, `63.36% / 71.76%` at `-5 dB` SNR (exact-SNR pink noise + `60 Hz` hum; the levels of `arXiv:2509.14128v2` Table 6, not its MUSAN noise). Every report carries raw, canonical and OpenASR-normalized WER plus the one-word quantum of its denominator; `--compare BASELINE.json` adds the paired utterance-level bootstrap 95% CI and exact sign test of the WER difference between two runs (see [Weight Optimization §1](docs/weight-optimization.md#scalar-composite-fitness--gate-tolerances)).
- **Custom vocabulary (`--vocab`):** raises domain jargon recall from `25.0%` → **`81.25%` batch** / **`75.0%` live** with `0` silence insertions (`+1/646` words on general speech; see [Weight Optimization §4](docs/weight-optimization.md#4-runtime-hotword-shallow-fusion--offline-vocabulary-learning)).

<details>
<summary><strong>Reproduce benchmarks</strong></summary>

```sh
python3 bench/latency.py --backend parakeet-coreml --precision q4
python3 bench/latency.py --backend parakeet-ane --precision q8
python3 bench/latency.py --json baseline.json && python3 bench/latency.py --baseline baseline.json --max-regression-pct 10

uv run ane-weights eval quality --json /tmp/eval_q4.json \
  --configs parakeet-coreml:q4:batch parakeet-coreml:q4:live parakeet-ane:q8:batch parakeet-ane:q8:live
uv run ane-weights eval compare --a /tmp/eval_q4.json --b /tmp/eval_q4.json \
  --config-a parakeet-coreml:q4:batch --config-b parakeet-coreml:q4:live
uv run ane-weights eval health-gates --backend parakeet-coreml --precision q4
uv run ane-weights corpus-audit --builtin --strict

# SNR sweep (25 / 10 / 5 / 0 / -5 dB) saved as a baseline, then a later run compared against it:
# paired-bootstrap 95% CI and sign test per config and normalizer (raw, norm, open_asr)
uv run ane-weights eval quality --snr-sweep --configs parakeet-coreml:q4:batch parakeet-coreml:q4:live --json baseline.json
uv run ane-weights eval quality --snr-sweep --configs parakeet-coreml:q4:batch parakeet-coreml:q4:live --compare baseline.json

uv run ane-weights eval multilingual --backend parakeet-coreml --precision q4   # 3 WER normalizers, Wilson CIs, um/er retention

# Public Hugging Face Parquet human corpora (HTTP Range streaming, zero auth, cached WAVs + paired --compare):
uv run ane-weights eval corpus --list-presets
uv run ane-weights eval corpus --preset librispeech-clean --max-clips 200 --backend parakeet-coreml --precision q4 --json ls_base.json
uv run ane-weights eval corpus --preset mls-es --max-clips 100 --backend parakeet-coreml --precision q4
```

</details>

## Architecture

<div align="center">
<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/dataflow-dark.svg">
  <source media="(prefers-color-scheme: light)" srcset="assets/dataflow-light.svg">
  <img alt="Live dictation 80 ms streaming data flow" src="assets/dataflow-light.svg" width="760">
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

### Strict Downward CMake Module DAG

Each static library may depend only on rows below it (`tests/python/test_coding_rules.py`):

| Path | Target(s) | Responsibility | External dependencies |
|---|---|---|---|
| `src/cli/` | `ane-dictate` | CLI parser, SHA-256 model downloader, composition root | Foundation, Network |
| `src/daemon/` | `dictate_daemon` | Unix socket protocol, `kqueue` reactor, `DaemonSessionFSM` | — |
| `src/platform/` | `dictate_platform` | CoreAudio capture, `CGEventTap` hotkeys/typing, Liquid Glass HUD | AppKit, AudioToolbox; no ML |
| `src/asr/` | `dictate_asr`, `dictate_cohere_*`, `dictate_parakeet_*`, `dictate_whistle`, `dictate_int8` | Transcriber factory, quiet-point chunking, Cohere 2.0 (`2.0B`/`Nano`), Parakeet TDT v3 & Whistle runtimes, NEON SDOT INT8 GEMV | CoreML, `ane-native`, MLX, Accelerate |
| `src/ane/` | `dictate_ane_io`, `dictate_ane_ir` | Portable NEON binary16 & `SafetensorsFile` (`io`); macOS MIL 1.3 IR & `MILBlob v2` (`ir`) | Accelerate (`ir` only) |
| `src/core/` | `dictate_core` | Domain types, WAV/VAD, config, wait-free `SpscQueue`, `LiveStream` FSM | C++17 standard library only |

`ane-dictate-ios` (**Silba**) compiles `src/core/{audio_io,stream,transcript}.cpp`, `src/ane/{fp16,safetensors}.cpp`, `src/asr/{int8_gemv,long_audio,transcriber}.cpp`, `src/asr/cohere/{cohere_cpu.cpp,cohere_coreml.mm}`, and `src/asr/parakeet/{common,frontend,hotwords,parakeet_coreml,tdt_decoder,vocab_config}` with `ANE_DICTATE_COREML_ONLY=1` (`0` private `_ANE*` symbols), pairing this streaming engine with a `100%`-ANE neural touch scorer (`SilbaTouchHot.mlmodelc`, `1.06 ms` p50 ANE eval / `1.37 ms` p50 loopback IPC RTT on A16) and a `2.1 MB` 7-language Bayesian keyboard.

| Component | Guide |
|---|---|
| Systems & Data-Oriented Coding Rules | [`CODING_RULES.md`](CODING_RULES.md) |
| Core Streaming & Audio Primitives | [`src/core/README.md`](src/core/README.md) |
| ANE Binary16, `SafetensorsFile`, `MILBlob v2` & MIL 1.3 IR | [`src/ane/README.md`](src/ane/README.md) |
| ASR Backends & NEON INT8 Decoder | [`src/asr/README.md`](src/asr/README.md) |
| Daemon, `DaemonSessionFSM` & Unix Socket IPC | [`src/daemon/README.md`](src/daemon/README.md) |
| Weight Optimization, Cohere 2.0 & CoreML Export | [`docs/cohere-transcribe-architecture.md`](docs/cohere-transcribe-architecture.md) · [`python/ane_weights/README.md`](python/ane_weights/README.md) · [`docs/weight-optimization.md`](docs/weight-optimization.md) · [`docs/ane-hardware.md`](docs/ane-hardware.md) |
| Latency, WER & Memory Benchmarks | [`bench/README.md`](bench/README.md) |

## Design & Trade-offs

- **CoreML ANE default (`parakeet-coreml:q4`) vs Raw MIL ANE (`parakeet-ane:q8`) vs MLX (`parakeet-mlx`):** `parakeet-coreml:q4` combines 2-Pass Alternating Centroid-GPTQ Hybrid Q4 in a single weight-shared 3-bucket `encoder.mlmodelc` (`T in {32, 64, 112}`, `522.74 MB`, `-49.6%` disk vs separate `t32`+`t112`, `2,126/2,126` `100%` ANE ops via public `CoreML.framework`), Weight-Space Programmed FP16 `cpu_head.safetensors` (`43.61 MB`, restoring acoustic-vs-predictor joint energy balance + terminal `?` row/bias calibration), incremental bit-exact STFT `MelScratch` prefix caching, and contiguous planar binary16 `Fp16Backing` (`87–99 ms` warm boot, `165–178 MB` RSS, `0%` GPU). `parakeet-ane:q8` compiles `model.safetensors` directly via `_ANEInMemoryModel` (`~12.2 s` boot, `1.42 GB` RSS); `parakeet-mlx` boots in `0.29 s` on Metal for one-shot CLI runs.
- **Long audio: quiet-point cuts with adaptive `1.0 s` overlap + word-LCS merging:** `transcribe` cuts recordings at the quietest `100 ms` window near the `8.8 s` bucket limit; only a cut through speech makes the next piece start `1.0 s` earlier, and the words both pieces heard are merged on a timestamp-anchored longest common subsequence (the chunk-overlap + LCS scheme of `arXiv:2509.14128v2` §6.4.1 on words instead of tokens; [Weight Optimization §6.4](docs/weight-optimization.md#64-long-form-audio)).
- **Three weight-shared ANE buckets (`T=32`, `T=64`, `T=112`) + `80 ms` 1-frame live ticks + `8.8 s` chunking:** Aligns the streaming tick cadence (`80 ms` = `5 × 16 ms` capture buffers = 1 FastConformer `8×` frame), covers `<= 2.56 s`, `<= 5.12 s`, and `<= 8.96 s` windows from one weight blob without `T=112` zero-padding waste on medium utterances (`-11.9%` `long_en` latency), and avoids the `T=264` ANE SRAM cliff.
- **M2/M4 ANE Fixed-Point Hardening ([`docs/ane-hardware.md`](docs/ane-hardware.md)):** Prevents `±32,768` fixed-point accumulator saturation and sticky-`Inf` faults via peak-guarded `layer_norm`, FP16 outlier promotion, algebraic `1/8` `dw_conv` scaling (`×8` post-conv), and `0.5·tanh(0.5·x)+0.5` gates.
- **P-Core L2 NEON SDOT Decoder & Zero-Alloc Hotword Trie:** Per-row symmetric INT8 (`vdotq_s32`) cuts TDT LSTM/joint decode `3.6×`, paired with a flat Aho-Corasick BPE hotword trie (`-6.0`/`-8.0` blank plausibility gates) and live `reload-vocab`.
- **Append-Only `LiveStream` & `300×38` Liquid Glass HUD:** Never emits synthetic Backspaces or touches the clipboard. `-60 dBFS` speech-band VAD (`~90 Hz`) + adaptive noise floor drops pause ANE duty cycle to `0%`, freezing redundant `150..299 ms` pre-pause ANE ticks once the frontier word agrees, committing pre-pause words at `300 ms`, resolving open-tail sentence punctuation (`.?!`) before settling at `900 ms`, and compacting windows at `1.6 s` with full Reduce Motion and VoiceOver error announcements.

## Configuration

Optional `~/.config/ane-dictate/config` (precedence: CLI > `ANE_DICTATE_*` env > config > defaults):

```ini
backend     = cohere-coreml                    # auto: cohere-coreml (prefers 2.0B 'cohere', else 'cohere-nano') | parakeet-coreml | parakeet-ane | parakeet-mlx | whistle
precision   = q8                               # auto: q8 (cohere-coreml when coreml_q8 exists, and parakeet-ane) | q4
lang        = auto                             # auto | comma-separated subset across 30 ISO 639-1 languages
vocab       = ~/.config/ane-dictate/vocab.json # auto-discovered vocab.{json,txt}
hotkey      = true                             # true | false
max_minutes = 0                                # auto-stop minutes; 0 = unlimited
```

```sh
ane-dictate download [--backend B] [--precision P] [--stock] [--allow-metered] [--model DIR]
ane-dictate serve [--backend B] [--precision P] [--model DIR] [--socket PATH] [--lang LANG] [--vocab PATH] [--no-hotkey]
ane-dictate doctor [--socket PATH] | start | stop [--lang LANG] | abort | status | reload-vocab [--socket PATH] [--vocab PATH] | --version
ane-dictate transcribe [--format txt|srt|vtt|json|md] [-o FILE | --output-dir DIR] [-r] [-q] FILE-OR-DIR...
```

`transcribe` decodes WAV, M4A, MP3, FLAC, CAF, and AIFF of arbitrary duration in constant memory via Core Audio (no `ffmpeg`). Logs: `$(brew --prefix)/var/log/ane-dictate.log`. Socket protocol (`$TMPDIR/ane-dictate.sock`, `0600`, `getpeereid`): `START`, `STOP [lang]`, `ABORT`, `STATUS`, `RELOAD_VOCAB [path]`, `TRANSCRIBE /abs/path.wav [lang]`.

<details>
<summary><strong>Build from Source, Tests &amp; Offline Export</strong></summary>

Requires Apple silicon macOS, Xcode CLT, CMake ≥ 3.28, and optional `brew install mlx` (`-DANE_DICTATE_MLX=OFF` builds without MLX):

```sh
cmake --preset default && cmake --build --preset default -j
ctest --preset default --output-on-failure              # -L unit | integration | python | model
cmake --preset tsan && cmake --build --preset tsan -j && ctest --preset tsan -L unit --output-on-failure

# Optional: re-export gated Cohere 2.0, Parakeet CoreML, or Whistle weights from stock checkpoints
uv run ane-weights cohere-pipeline --model "$HOME/Library/Application Support/ane-dictate/cohere" --buckets 112
uv run ane-weights cohere-pipeline --model "$HOME/Library/Application Support/ane-dictate/cohere-nano" --buckets 32,112
ane-dictate download --backend parakeet-ane
uv run --python 3.12 --script export/parakeet_coreml.py --precision q4 --q4-policy hybrid --gptq
uv run --script export/whistle/export.py --download --out "$HOME/Library/Application Support/ane-dictate/model"
```

Pins upstream [`paoloanzn/ane-native`](https://github.com/paoloanzn/ane-native) at `68e7e97` with [`patches/ane-native-v0.2.0.patch`](patches/ane-native-v0.2.0.patch) (`-DANE_NATIVE_SOURCE_DIR=/path/to/ane-native` for offline builds).

</details>

## Acknowledgments

Builds on the ANE reverse-engineering and runtime work of **José Ignacio Naranjo** ([M2 Neural Engine FPGA](https://joseignacio.vercel.app/m2-neural-engine-fpga), [`123-code/Apple-Neural-Engine`](https://github.com/123-code/Apple-Neural-Engine)), **Spencer H. Bryngelson** ([`arXiv:2606.22283`](https://arxiv.org/abs/2606.22283)), and **Paolo Anzini** ([`paoloanzn/ane-native`](https://github.com/paoloanzn/ane-native)).

## License

Apache-2.0. Model weights (`CohereLabs/cohere-transcribe-2.0` and `CohereLabs/cohere-transcribe-2.0-nano` under **Apache-2.0**; `avion23/parakeet-tdt-0.6b-v3-ane` derived under **CC-BY-4.0** from NVIDIA's [`nvidia/parakeet-tdt-0.6b-v3`](https://huggingface.co/nvidia/parakeet-tdt-0.6b-v3); and `Cactus-Compute/whistle`) are downloaded/exported separately under their respective licenses.
