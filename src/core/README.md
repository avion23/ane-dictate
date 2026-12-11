# Core Streaming & Audio Primitives (`src/core/`)

## What
Platform-free C++17 core compiled into every target (macOS daemon/CLI and `ane-dictate-ios` via `submodules/ane-dictate`): unified audio constants ([`audio_constants.hpp`](audio_constants.hpp)), WAV I/O + VAD ([`audio_io.hpp`](audio_io.hpp)), rolling sample buffer ([`sample_window.hpp`](sample_window.hpp)), live stabilization FSM ([`stream.hpp`](stream.hpp)), config ([`config.hpp`](config.hpp)), transcript formatters ([`transcript.hpp`](transcript.hpp)), and domain types ([`types.hpp`](types.hpp)).

## Why
Keeping the streaming state machine, pause gating, and sample window math pure C++ (no AppKit/AudioToolbox/CoreML dependencies) lets the daemon, `eval-stream`, and iOS app execute identical logic and run fast unit verification under TSan/Release.

## How
- **Low-latency `LiveStream` stabilization ([`stream.hpp`](stream.hpp)):**
  - `Phase` FSM (`listening` → `speech` → `paused` → `settled` → `idle`) drops silence/pause ANE duty cycle to `0%` using `-60 dBFS` speech-band VAD and an adaptive noise floor (`10%/s` rise cap).
  - Stabilizes typed text via LocalAgreement (`active_agreement = 2`, `fast_agreement = 2` at `fast_confidence = 0.85`, `onset_speech_span = 320 ms` unsure-only cold-onset language-ID guard, `right_horizon = 240 ms`, `fast_horizon = 120 ms`, `word_pause = 300 ms`, `utterance_pause = 900 ms`, `compact_pause = 1.6 s`).
  - Window length capped at `window_limit = 22 s` (`timed_window_limit = 7.0 s` + anchor context) with inter-word quiet-point trimming.
- **Explicit buffer ownership ([`sample_window.hpp`](sample_window.hpp)):**
  - `SampleWindow::Mode` (`unbounded` vs `sliding_window`): removes the artificial 5-minute `max_record_samples` cap for socket `START`/`STOP` recordings while keeping live dictation memory bounded by `sliding_window`.
- **Single audio constant source ([`audio_constants.hpp`](audio_constants.hpp)):** Shares `16 kHz` `sample_rate`, `80 ms` `live_tick_ms` (`1` FastConformer `8×` frame), `-60 dBFS` `speech_gate_rms`, and `60 s` `window_cap_samples` identically with iOS.

## Constraints & Invariants
- **Pure C++ standard library only:** `audio_io.cpp`, `stream.cpp`, and headers compiled by `ane-dictate-ios` must contain zero macOS-only APIs (`AppKit`, `AudioToolbox`).
- **Typed text is append-only:** `Agreement` and `LiveStream` never emit synthetic Backspaces.
- **Active-language bitmask ([`types.hpp`](types.hpp)):** `LanguageMask` (`32`-bit bitset over all `30` supported ISO 639-1 languages — `25` Parakeet European languages + `ar, ja, ko, vi, zh` for Cohere Transcribe 2.0) keeps all pieces active under `auto`, locks Cohere's 6-token prompt when a single language is selected (or uses `<|unklang|>` for code-switching), and masks inactive Parakeet scripts/diacritics when a subset is active.
