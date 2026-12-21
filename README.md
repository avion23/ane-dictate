<div align="center">
<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/logo-dark.svg">
  <source media="(prefers-color-scheme: light)" srcset="assets/logo-light.svg">
  <img alt="ane-dictate" src="assets/logo-light.svg" width="300">
</picture>

<p><strong>Neural Engine speech recognition for Apple silicon &middot; 0% GPU</strong></p>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/hud-preview-dark.svg">
  <source media="(prefers-color-scheme: light)" srcset="assets/hud-preview-light.svg">
  <img alt="ane-dictate floating 300x38 HUD capsule showing live streaming dictation" src="assets/hud-preview-light.svg" width="348">
</picture>
<br>
<sub>Floating 300&times;38 HUD capsule &middot; 20 Hz mic level &middot; committed text vs. pending tail</sub>
</div>

---

`ane-dictate` runs local push-to-talk dictation on the Apple Neural Engine, typing words directly at your macOS cursor with zero GPU usage and without touching the clipboard. Powered by **Cohere Transcribe 2.0** (`cohere-coreml`, 2.0B, 14 languages) on public `CoreML.framework` ANE + a NEON INT8/Q4 CPU decoder.

## Quickstart

```sh
brew tap avion23/ane-dictate https://github.com/avion23/ane-dictate
brew install avion23/ane-dictate/ane-dictate
ane-dictate download                     # Cohere Transcribe 2.0 Q4 (unified macOS & iOS bundle)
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

Measured on Apple M4 Max with weight-repaired `v2` bundles (100% ANE encoder placement, 0% GPU; warm-daemon medians with weights hosted in `aned`; see [`bench/README.md`](bench/README.md) and [`docs/cohere-transcribe-architecture.md`](docs/cohere-transcribe-architecture.md) for full tables and statistical gates):

| Preset | Short (5.6 s) | Long (17.9 s, ANE \|\| CPU) | Warm Load | Daemon Footprint | 6-Lang OpenASR WER (N = 11,949, 95% CI) | GPU |
|---|---:|---:|---:|---:|---:|---:|
| **`cohere-coreml` `q4`** *(unified macOS & iOS)* | **46.4 ms** (121×) | **133.9 ms** (134×) | 245 ms | 71–73 MB *(242 MB RSS)* | **4.83%** [4.46, 5.23] | 0% |
| `cohere-coreml` `q8` *(retired historical ref.)* | 47.4 ms (119×) | 131.6 ms (136×) | 234 ms | 62–73 MB *(242 MB RSS)* | 4.76% [4.39, 5.16] | 0% |

<div align="center">
<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/perf-latency-dark.svg">
  <source media="(prefers-color-scheme: light)" srcset="assets/perf-latency-light.svg">
  <img alt="Apple Silicon throughput (119x to 136x real-time on M4 Max, 39x on A16) and single-chunk stage share (79% ANE on M4 Max vs 58% CPU decoder on A16)" src="assets/perf-latency-light.svg" width="840">
</picture>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/perf-accuracy-dark.svg">
  <source media="(prefers-color-scheme: light)" srcset="assets/perf-accuracy-light.svg">
  <img alt="Noise robustness SNR sweep (+25 to -5 dB with 95% Wilson CIs) and non-speech hallucination repair (72/1008 to 6/1008, held-out clean 12/315 to 0/315)" src="assets/perf-accuracy-light.svg" width="840">
</picture>
</div>

<details>
<summary><strong>Full metrics (3-WER breakdown, CIs) &amp; reproduce commands</strong></summary>

- **`eval_quality_v1 --snr-sweep` (N = 1,301):** `q8` 4.30% OpenASR & norm WER (5.76% raw); `q4` 5.00% OpenASR & norm WER (6.46% raw) on `v2` RTN bundles, `4.38%` (`4.46%` with `v3 Q4_b64` decoder, `66/67` ties, 95% BCa `[+0.00%, +0.42%]` TOST PASS) on GPTQ-W4 `coreml_q4`, and `4.30%` OpenASR & norm WER (`5.76%` raw, `ECE 0.0164`, `120.8×` RTFx, `1,215.2 MiB` dual-bucket `T=32+112`) on full 48L GPTQ-W4 MultiFunction + `v3 Q4_b64` (`--lang auto`).
- **First-principles runtime + `v3 Q4_b64` decoder (M4 Max AC, `runs=10`):** `short_2s` (`T=32`) cold 1st `28.5 → 25.5 ms` (Dec `9.8 → 5.9 ms`, `-40%`), `long_en` warm Dec `63.85 → 54.50 ms` (`-14.6%`, `133.5 ms` total, `134.4×` RTFx), 63-tick live Dec `535.2 → 447.6 ms` (`-16.4%`), `cpu_head` `159.1 → 96.8 MiB` (`-39.2%`), process RSS `-57` to `-63 MB`. Subsequent `128 B` alignment + `LaneTeam` (`n_lanes_` clamped `1..8`, `static_gemv_` static partition on homogeneous P-core M-series vs work-stealing on P+E iPhones) + fused NEON kernels (`quantize_block64_regs`, `rmsnorm_and_rope_vec`, paired GQA-2 self-attention, `summarize_logits_neon`) cut `sample_en` decoder `7.50 → 6.60 ms` (`1.14×`) and live stream decoder `-27.8%` in lockstep A/B.
- **`locked_strat600` (6 languages, `gemv8_b64`, N = 11,949 OpenASR / 11,785 norm / 11,763 raw):** `q8` 4.76% [4.39, 5.16] OpenASR (4.90% norm, 5.01% raw); `q4` 4.83% [4.46, 5.23] OpenASR (4.98% norm, 5.11% raw).
- **Weight-space hallucination repair (`L5–L7 ffn.down_proj`):** 72/1,008 → 6/1,008 (7.1% → 0.6%) across all 8 modes; held-out all 8 modes 30/504 → 3/504 (6.0% → 0.6%); held-out clean modes 12/315 → 0/315 (3.8% → 0.0%, Wilson 95% upper 1.2%). Speech preservation: 69/69 `eval_quality_v1` clips unchanged error counts (Δ 0.00 pp [0.00, 0.00], N = 1,301).

```sh
python3 bench/latency.py --backend cohere-coreml --precision q4
python3 bench/latency.py --backend cohere-coreml --precision q4 --json base.json --baseline base.json --max-regression-pct 10
uv run ane-weights eval quality --snr-sweep --model "$HOME/Library/Application Support/ane-dictate/cohere" --configs cohere-coreml:q4:batch cohere-coreml:q4:live
uv run bench/render_figs.py --check
```
</details>

## Architecture

```mermaid
flowchart LR
  subgraph daemon["ane-dictate daemon · 62–73 MB footprint (lock-free C++17)"]
    cap["CoreAudio 16 kHz<br/>SPSC ring · silence gate"]
    chk["Chunking<br/>T = 32 / 112 MultiFunction · 1 s overlap"]
    dec["NEON INT8 / Q4_b64 Decoder<br/>8L GQA · 96.8–159 MiB mmap"]
    out["Direct Cursor Type<br/>AXUIElement<br/>HUD &amp; iOS FFI"]
  end

  subgraph aned["aned system service · 0% GPU"]
    enc["CoreML ANE Encoder<br/>48L · 3 × 16L stages<br/>5,583 / 5,583 ops"]
  end

  offline["ane-weights offline<br/>Stock 2.0B → VJP Repair<br/>Gauges → 5-Gate Export"]

  cap --> chk
  chk -->|"chunk N+1"| enc
  enc -->|"ANE || CPU"| dec
  dec --> out
  offline -.->|"ane-dictate download"| enc
```

Dependencies flow strictly downward across isolated modules ([`CODING_RULES.md`](CODING_RULES.md)):

- **Core & ANE primitives ([`src/core/`](src/core/README.md), [`src/ane/`](src/ane/README.md)):** Pure C++17 streaming FSM, wait-free audio rings, and portable binary16/`SafetensorsFile` I/O with zero locks and zero private ANE symbols.
- **ASR runtime & macOS daemon ([`src/asr/`](src/asr/README.md), [`src/daemon/`](src/daemon/README.md)):** Single-owner `cohere-coreml` runtime placing the full encoder on public `CoreML.framework` ANE (`aned` keeps weights out of caller RSS), overlapping `ANE || CPU` chunks on long audio, and injecting text directly via verified `AXUIElement` edits.
- **Portable FFI & offline weight pipeline ([`src/ffi/dictate_ffi.h`](src/ffi/dictate_ffi.h), [`python/ane_weights/`](python/ane_weights/README.md)):** Shared C11 CoreML FFI for macOS and iOS (gating MultiFunction `t32` to `>= 512 MiB` available RAM with isolated `t32`/`t112` E5RT stamps/plan caches and App Group `dev.anedictate.e5vault`), plus overflow-safe ANE export ([`docs/ane-hardware.md`](docs/ane-hardware.md), [`docs/cohere-transcribe-architecture.md`](docs/cohere-transcribe-architecture.md)) and model-agnostic Jacobian Lens / weight-space repair ([`docs/weight-optimization.md`](docs/weight-optimization.md)).

## Configuration

Optional `~/.config/ane-dictate/config` (precedence: CLI > `ANE_DICTATE_*` env > config > defaults):

```ini
backend        = cohere-coreml                    # cohere-coreml (alias: cohere)
precision      = q4                               # q4 (unified 2.0B Q4 across macOS & iOS)
lang           = auto                             # auto | comma-separated ISO 639-1 codes (14 langs)
# vocab        = ~/.config/ane-dictate/vocab.json # auto-discovered vocab.{json,txt} if present
hotkey         = true                             # true | false
# voice_commands = false                          # opt-in bilingual voice editing commands
max_minutes    = 0                                # auto-stop minutes; 0 = unlimited
```
CLI: `ane-dictate download|serve|doctor|start|stop|abort|status|reload-vocab|transcribe|bench|--version` (`--help` for flags; `doctor --trace` dumps the daemon diagnostic ring, `download --allow-metered` permits cellular/Hotspot downloads, `serve --no-hud` runs headless without the floating capsule, `serve --voice-commands` enables voice editing commands).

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
