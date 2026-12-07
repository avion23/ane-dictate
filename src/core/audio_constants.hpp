#pragma once
#include <cstddef>
#include <cstdint>

namespace dictate::audio {
inline constexpr size_t sample_rate = 16000;
inline constexpr size_t live_tick_ms = 100;
inline constexpr size_t live_tick_samples = sample_rate * live_tick_ms / 1000;
inline constexpr size_t capture_buffer_ms = 16;
inline constexpr size_t capture_buffer_samples = sample_rate * capture_buffer_ms / 1000;
inline constexpr size_t capture_buffer_count = 10;
inline constexpr uint32_t level_emit_interval_ms = 30;
inline constexpr double speech_gate_rms = 0.0010;    // -60 dBFS
inline constexpr double ambient_ceiling_rms = 7e-3;  // -43 dBFS
inline constexpr double onset_ratio = 1.8;
inline constexpr double ambient_tail_ratio = 0.18;
inline constexpr double ambient_max_cv = 0.5;
inline constexpr double floor_headroom = 1.5; // +3.5 dB: how far above a noise floor a level still is that noise
inline constexpr size_t min_speech_span = sample_rate * 15 / 100;
inline constexpr float finish_audible_peak = 0.002f;
inline constexpr size_t window_cap_samples = 60 * sample_rate;
} // namespace dictate::audio
