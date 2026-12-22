# Core Streaming & Audio Primitives (`src/core/`)

## What
Platform-free C++17 core compiled into every target (macOS daemon/CLI and `dictate_ffi` callers): unified audio constants ([`audio_constants.hpp`](audio_constants.hpp)), WAV I/O + VAD ([`audio_io.hpp`](audio_io.hpp)), wait-free SPSC rings ([`spsc_queue.hpp`](spsc_queue.hpp)), rolling sample buffer ([`sample_window.hpp`](sample_window.hpp)), live stabilization FSM ([`stream.hpp`](stream.hpp), `stream_agreement.cpp`, `stream_audio.cpp`, `stream_internal.hpp`), HUD presentation state ([`hud_state.hpp`](hud_state.hpp)), real-time callback helpers ([`realtime.hpp`](realtime.hpp)), deterministic EN/DE voice-editing post-processor ([`voice_commands.hpp`](voice_commands.hpp)), privacy-safe diagnostic ring ([`diag_trace.hpp`](diag_trace.hpp)), RFC 3629 UTF-8 & RFC 8259 JSON reader/writer primitives ([`utf8.hpp`](utf8.hpp), [`json.hpp`](json.hpp)), config ([`config.hpp`](config.hpp)), transcript formatters ([`transcript.hpp`](transcript.hpp)), and domain types ([`types.hpp`](types.hpp)).

## Why
Keeping the streaming state machine, pause gating, and sample window math pure C++ (no AppKit/AudioToolbox/CoreML dependencies) lets the daemon, `eval-stream`, and iOS app execute identical logic and run fast unit verification under TSan/Release.

## How
- **Low-latency `LiveStream` stabilization ([`stream.hpp`](stream.hpp)):**
  - `Phase` FSM (`listening` → `speech` → `paused` → `settled` → `idle`) drops silence/pause ANE duty cycle to `0%` using `-60 dBFS` speech-band VAD and an adaptive noise floor (`10%/s` rise cap).
  - Stabilizes typed text via LocalAgreement (`active_agreement = 3`, `fast_agreement = 2` at `fast_confidence = 0.90` and `fast_margin = 0.35`, `onset_speech_span = 320 ms` unsure-only cold-onset language-ID guard, `right_horizon = 400 ms`, `fast_horizon = 160 ms`, `word_pause = 300 ms`, `utterance_pause = 900 ms`, `compact_pause = 1.6 s`).
  - Window length capped at `window_limit = 22 s` (`timed_window_limit = 7.8 s`, `single_bucket_limit = 8.4 s` + anchor context) with inter-word quiet-point trimming and reusable zero-alloc `TranscribeSpan` / `conditioned_buf_` windows.
- **Wait-free operational diagnostics ([`diag_trace.hpp`](diag_trace.hpp)):** `DiagTraceRing<256>` pairs a 256-slot primary sequence ring with a 64-slot pinned milestone ring so 12.5 Hz `asr_eval`/`word_commit` ticks never evict `engine_load`, `mic_start`/`mic_stop`, `route_change`, `mic_drop`, `final_flush`, `warning`, or `error` diagnostics.
- **Explicit buffer ownership ([`sample_window.hpp`](sample_window.hpp)):**
  - `SampleWindow::Mode` (`unbounded` vs `sliding_window`): removes the artificial 5-minute recording cap for socket `START`/`STOP` recordings while keeping live dictation memory bounded by `sliding_window`.
- **Single audio constant source ([`audio_constants.hpp`](audio_constants.hpp)):** Shares `16 kHz` `sample_rate`, `80 ms` `live_tick_ms` (`1` FastConformer `8×` frame), `-60 dBFS` `speech_gate_rms`, and `60 s` `window_cap_samples` across all targets.

## Constraints & Invariants
- **Pure C++ standard library only:** `src/core/` sources and headers contain zero macOS-only APIs (`AppKit`, `AudioToolbox`).
- **Typed text is append-only:** `Agreement` and `LiveStream` never emit synthetic Backspaces.
- **Active-language bitmask ([`types.hpp`](types.hpp)):** `LanguageMask` (`32`-bit bitset over `14` Cohere ISO 639-1 languages plus order-preserving `primary`) applies an RMSNorm-invariant soft unit-sphere prior over `<|unklang|>` without hard-locking Cohere's 6-token prompt to a single language.
