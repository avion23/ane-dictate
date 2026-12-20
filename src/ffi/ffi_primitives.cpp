#include "ffi/ffi_internal.hpp"

#include "core/audio_io.hpp"
#include "core/diag_trace.hpp"
#include "core/sample_window.hpp"
#include "core/spsc_queue.hpp"
#include "core/stream.hpp"
#include "core/voice_commands.hpp"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstddef>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <string>

namespace {
using namespace dictate;
using namespace dictate::ffi_detail;

// Steady-state 2nd-order 80 Hz Butterworth high-pass coefficients (Q = 1/sqrt(2), fs = 16 kHz, transposed DF-II),
// bit-identical to dictate::HighPassFilter::process() once the initial 20 ms (320-sample) fade-in completes.
struct FfiHpfBiquad {
    double b0, b1, b2, a1, a2;
};
constexpr double ffi_ct_cos(double x) noexcept {
    const double x2 = x * x;
    return 1.0 - x2 * (1.0 / 2.0 - x2 * (1.0 / 24.0 - x2 * (1.0 / 720.0 - x2 * (1.0 / 40320.0 - x2 / 3628800.0))));
}
constexpr double ffi_ct_sin(double x) noexcept {
    const double x2 = x * x;
    return x * (1.0 - x2 * (1.0 / 6.0 - x2 * (1.0 / 120.0 - x2 * (1.0 / 5040.0 - x2 * (1.0 / 362880.0 - x2 / 39916800.0)))));
}
constexpr double ffi_ct_sqrt(double v) noexcept {
    double x = v;
    for (int i = 0; i < 16; ++i)
        x = 0.5 * (x + v / x);
    return x;
}
constexpr FfiHpfBiquad make_ffi_hpf_80hz() noexcept {
    constexpr double pi = 3.14159265358979323846;
    constexpr double w0 = 2.0 * pi * 80.0 / double(audio::sample_rate);
    constexpr double cos_w0 = ffi_ct_cos(w0);
    constexpr double alpha = ffi_ct_sin(w0) / ffi_ct_sqrt(2.0);
    constexpr double inv_a0 = 1.0 / (1.0 + alpha);
    constexpr double b0 = 0.5 * (1.0 + cos_w0) * inv_a0;
    return FfiHpfBiquad{b0, -(1.0 + cos_w0) * inv_a0, b0, -2.0 * cos_w0 * inv_a0, (1.0 - alpha) * inv_a0};
}
constexpr FfiHpfBiquad kFfiHpf80Hz = make_ffi_hpf_80hz();
constexpr double ffi_ct_abs(double x) noexcept { return x < 0.0 ? -x : x; }
static_assert(ffi_ct_abs(kFfiHpf80Hz.b0 + kFfiHpf80Hz.b1 + kFfiHpf80Hz.b2) < 1e-15 &&
              ffi_ct_abs((kFfiHpf80Hz.b0 - kFfiHpf80Hz.b1 + kFfiHpf80Hz.b2) /
                             (1.0 - kFfiHpf80Hz.a1 + kFfiHpf80Hz.a2) -
                         1.0) < 1e-14 &&
              ffi_ct_abs(kFfiHpf80Hz.a2) < 1.0 && (1.0 + kFfiHpf80Hz.a1 + kFfiHpf80Hz.a2) > 0.0 &&
              (1.0 - kFfiHpf80Hz.a1 + kFfiHpf80Hz.a2) > 0.0);


constexpr DiagKind to_diag_kind(dictate_diag_kind_c kind) noexcept DICTATE_NONBLOCKING {
    switch (kind) {
    case DICTATE_DIAG_NONE:
        return DiagKind::none;
    case DICTATE_DIAG_MIC_START:
        return DiagKind::mic_start;
    case DICTATE_DIAG_MIC_STOP:
        return DiagKind::mic_stop;
    case DICTATE_DIAG_MIC_DROP:
        return DiagKind::mic_drop;
    case DICTATE_DIAG_ROUTE_CHANGE:
        return DiagKind::route_change;
    case DICTATE_DIAG_ASR_EVAL:
        return DiagKind::asr_eval;
    case DICTATE_DIAG_WORD_COMMIT:
        return DiagKind::word_commit;
    case DICTATE_DIAG_FINAL_FLUSH:
        return DiagKind::final_flush;
    case DICTATE_DIAG_ENGINE_LOAD:
        return DiagKind::engine_load;
    case DICTATE_DIAG_WARNING:
        return DiagKind::warning;
    case DICTATE_DIAG_ERROR:
        return DiagKind::error;
    }
    return DiagKind::none;
}

constexpr dictate_voice_cmd_kind_c to_c_voice_cmd_kind(VoiceCommandKind kind) noexcept {
    switch (kind) {
    case VoiceCommandKind::none:
        return DICTATE_VOICE_CMD_NONE;
    case VoiceCommandKind::new_line:
        return DICTATE_VOICE_CMD_NEW_LINE;
    case VoiceCommandKind::new_paragraph:
        return DICTATE_VOICE_CMD_NEW_PARAGRAPH;
    case VoiceCommandKind::scratch_that:
        return DICTATE_VOICE_CMD_SCRATCH_THAT;
    case VoiceCommandKind::undo_sentence:
        return DICTATE_VOICE_CMD_UNDO_SENTENCE;
    }
    return DICTATE_VOICE_CMD_NONE;
}


static_assert(to_diag_kind(DICTATE_DIAG_ASR_EVAL) == DiagKind::asr_eval &&
              to_c_voice_cmd_kind(VoiceCommandKind::scratch_that) == DICTATE_VOICE_CMD_SCRATCH_THAT);
} // namespace

struct dictate_diag_trace_c {
    DiagTraceRing<256> ring;
};
static_assert(alignof(dictate_diag_trace_c) >= 128,
              "dictate_diag_trace_c must preserve 128 B cache-line alignment");

struct dictate_voice_cmd_c {
    VoiceCommandProcessor processor;
};

struct alignas(128) PollGateCoreLine {
    std::atomic<uint64_t> state{0};
    uint64_t hop_samples{1};
    std::atomic<uint64_t> scheduled_polls{0};
};

struct alignas(128) PollGateProducerLine {
    std::atomic<uint64_t> pushed_samples{0};
    std::atomic<uint64_t> dropped_samples{0};
    std::atomic<uint64_t> coalesced_hops{0};
};

struct alignas(128) PollGateConsumerLine {
    std::atomic<uint64_t> consumed_samples{0};
    std::atomic<uint64_t> closed_discarded_samples{0};
};

struct alignas(128) dictate_poll_gate_c {
    PollGateCoreLine core;
    PollGateProducerLine producer;
    PollGateConsumerLine consumer;

    static constexpr uint64_t kClosed = uint64_t(1) << 63;
    static constexpr uint64_t kInFlight = uint64_t(1) << 62;
    static constexpr uint64_t kSamplesMask = kInFlight - 1;
};
static_assert(alignof(dictate_poll_gate_c) >= 128,
              "dictate_poll_gate_c must align to 128 B Apple Silicon cache lines");
static_assert(sizeof(PollGateCoreLine) == 128, "PollGateCoreLine must occupy one 128 B cache line");
static_assert(sizeof(PollGateProducerLine) == 128, "PollGateProducerLine must occupy one 128 B cache line");
static_assert(sizeof(PollGateConsumerLine) == 128, "PollGateConsumerLine must occupy one 128 B cache line");
static_assert(sizeof(dictate_poll_gate_c) == 384,
              "dictate_poll_gate_c core, producer, and consumer lines must occupy three distinct 128 B cache lines");

struct dictate_speech_ring_c {
    SpscSampleRing ring{};
    alignas(128) std::atomic<float> latest_rms{0.f};
};
static_assert(alignof(dictate_speech_ring_c) >= 128,
              "dictate_speech_ring_c must align to 128 B Apple Silicon cache lines");
static_assert(offsetof(dictate_speech_ring_c, latest_rms) >= sizeof(SpscSampleRing),
              "dictate_speech_ring_c::latest_rms must sit on an isolated 128 B cache line");


extern "C" {

size_t dictate_sample_rate(void) DICTATE_NONBLOCKING { return dictate::audio::sample_rate; }
float dictate_speech_gate_rms(void) DICTATE_NONBLOCKING { return float(dictate::audio::speech_gate_rms); }
size_t dictate_level_emit_interval_ms(void) DICTATE_NONBLOCKING { return dictate::audio::level_emit_interval_ms; }
size_t dictate_live_tick_samples(void) DICTATE_NONBLOCKING { return dictate::audio::live_tick_samples; }
size_t dictate_window_cap_samples(void) DICTATE_NONBLOCKING { return dictate::audio::window_cap_samples; }
size_t dictate_next_tick_sample(size_t scheduled, size_t total_samples) DICTATE_NONBLOCKING {
    return dictate::LiveStream::next_tick_sample(scheduled, total_samples);
}

void dictate_hpf_reset(dictate_hpf_c *hpf) DICTATE_NONBLOCKING {
    if (!hpf)
        return;
    hpf->z1 = 0.0;
    hpf->z2 = 0.0;
    hpf->seen = 0;
}

float dictate_hpf_process_block(dictate_hpf_c *hpf, float *samples, size_t count) DICTATE_NONBLOCKING {
    if (!hpf || !samples || count == 0)
        return 0.f;
    double z1 = hpf->z1;
    double z2 = hpf->z2;
    size_t seen = hpf->seen;
    double sum_sq = 0.0;
    size_t i = 0;
    if (seen < dictate::HighPassFilter::fade_in_samples) {
        const size_t fade_end = std::min(count, dictate::HighPassFilter::fade_in_samples - seen);
        dictate::HighPassFilter cpp_hpf(z1, z2, seen);
        for (; i < fade_end; ++i) {
            const float raw = samples[i];
            const double x = dictate::detail::is_finite_f32(raw) ? double(raw) : 0.0;
            const float filtered = cpp_hpf.process(x);
            samples[i] = filtered;
            sum_sq += double(filtered) * double(filtered);
        }
        z1 = cpp_hpf.z1();
        z2 = cpp_hpf.z2();
        seen = cpp_hpf.seen();
    }
    const FfiHpfBiquad c = kFfiHpf80Hz;
    for (; i < count; ++i) {
        const float raw = samples[i];
        const double x = dictate::detail::is_finite_f32(raw) ? double(raw) : 0.0;
        const double y = c.b0 * x + z1;
        z1 = c.b1 * x - c.a1 * y + z2;
        z2 = c.b2 * x - c.a2 * y;
        const double clamped = y < -1.0 ? -1.0 : (y > 1.0 ? 1.0 : y);
        const float filtered = float(clamped);
        samples[i] = filtered;
        sum_sq += double(filtered) * double(filtered);
    }
    hpf->z1 = z1;
    hpf->z2 = z2;
    hpf->seen = seen;
    return float(__builtin_sqrt(sum_sq / double(count)));
}

float dictate_hpf_process_pcm16le_block(dictate_hpf_c *hpf, const void *pcm16le, float *dst_samples,
                                        size_t sample_count) DICTATE_NONBLOCKING {
    if (!hpf || !pcm16le || !dst_samples || sample_count == 0)
        return 0.f;
    const auto *bytes = static_cast<const uint8_t *>(pcm16le);
    constexpr double kInv32768 = 1.0 / 32768.0;
    double z1 = hpf->z1;
    double z2 = hpf->z2;
    size_t seen = hpf->seen;
    double sum_sq = 0.0;
    size_t i = 0;
    if (seen < dictate::HighPassFilter::fade_in_samples) {
        const size_t fade_end = std::min(sample_count, dictate::HighPassFilter::fade_in_samples - seen);
        dictate::HighPassFilter cpp_hpf(z1, z2, seen);
        for (; i < fade_end; ++i) {
            const uint16_t u = uint16_t(bytes[2u * i]) | uint16_t(uint16_t(bytes[2u * i + 1u]) << 8u);
            const auto s = static_cast<int16_t>(u);
            const float filtered = cpp_hpf.process(double(s) * kInv32768);
            dst_samples[i] = filtered;
            sum_sq += double(filtered) * double(filtered);
        }
        z1 = cpp_hpf.z1();
        z2 = cpp_hpf.z2();
        seen = cpp_hpf.seen();
    }
    const FfiHpfBiquad c = kFfiHpf80Hz;
    for (; i < sample_count; ++i) {
        const uint16_t u = uint16_t(bytes[2u * i]) | uint16_t(uint16_t(bytes[2u * i + 1u]) << 8u);
        const auto s = static_cast<int16_t>(u);
        const double x = double(s) * kInv32768;
        const double y = c.b0 * x + z1;
        z1 = c.b1 * x - c.a1 * y + z2;
        z2 = c.b2 * x - c.a2 * y;
        const double clamped = y < -1.0 ? -1.0 : (y > 1.0 ? 1.0 : y);
        const float filtered = float(clamped);
        dst_samples[i] = filtered;
        sum_sq += double(filtered) * double(filtered);
    }
    hpf->z1 = z1;
    hpf->z2 = z2;
    hpf->seen = seen;
    return float(__builtin_sqrt(sum_sq / double(sample_count)));
}

dictate_poll_gate_c *dictate_poll_gate_create(size_t hop_samples) {
    if (uint64_t(hop_samples) > dictate_poll_gate_c::kSamplesMask)
        return nullptr;
    return ffi_try_alloc<dictate_poll_gate_c>([&] {
        auto g = std::make_unique<dictate_poll_gate_c>();
        g->core.hop_samples = hop_samples > 1 ? uint64_t(hop_samples) : 1;
        return g.release();
    });
}

void dictate_poll_gate_destroy(dictate_poll_gate_c *gate) { delete gate; }

bool dictate_poll_gate_is_open(const dictate_poll_gate_c *gate) DICTATE_NONBLOCKING {
    if (!gate)
        return false;
    return (gate->core.state.load(std::memory_order_acquire) & dictate_poll_gate_c::kClosed) == 0;
}

bool dictate_poll_gate_audio_arrived(dictate_poll_gate_c *gate, size_t sample_count) DICTATE_NONBLOCKING {
    if (!gate || sample_count == 0)
        return false;
    const uint64_t add = uint64_t(sample_count);
    const uint64_t hop = gate->core.hop_samples;
    uint64_t cur = gate->core.state.load(std::memory_order_acquire);
    for (;;) {
        if (cur & dictate_poll_gate_c::kClosed) {
            gate->producer.dropped_samples.fetch_add(add, std::memory_order_relaxed);
            return false;
        }
        const uint64_t samples = cur & dictate_poll_gate_c::kSamplesMask;
        const uint64_t accepted = std::min(add, dictate_poll_gate_c::kSamplesMask - samples);
        const uint64_t next_samples = samples + accepted;
        const uint64_t overflow = add - accepted;
        if (!(cur & dictate_poll_gate_c::kInFlight) && next_samples >= hop) {
            const uint64_t next = dictate_poll_gate_c::kInFlight | next_samples;
            if (gate->core.state.compare_exchange_weak(cur, next, std::memory_order_acq_rel,
                                                       std::memory_order_acquire)) {
                if (accepted > 0)
                    gate->producer.pushed_samples.fetch_add(accepted, std::memory_order_relaxed);
                if (overflow > 0)
                    gate->producer.dropped_samples.fetch_add(overflow, std::memory_order_relaxed);
                gate->core.scheduled_polls.fetch_add(1, std::memory_order_relaxed);
                const uint64_t hops = next_samples / hop;
                if (hops > 1)
                    gate->producer.coalesced_hops.fetch_add(hops - 1, std::memory_order_relaxed);
                return true;
            }
        } else {
            const uint64_t next = (cur & ~dictate_poll_gate_c::kSamplesMask) | next_samples;
            if (gate->core.state.compare_exchange_weak(cur, next, std::memory_order_acq_rel,
                                                       std::memory_order_acquire)) {
                if (accepted > 0)
                    gate->producer.pushed_samples.fetch_add(accepted, std::memory_order_relaxed);
                if (overflow > 0)
                    gate->producer.dropped_samples.fetch_add(overflow, std::memory_order_relaxed);
                if (cur & dictate_poll_gate_c::kInFlight) {
                    const uint64_t prev_hops = samples / hop;
                    const uint64_t next_hops = next_samples / hop;
                    if (next_hops > prev_hops)
                        gate->producer.coalesced_hops.fetch_add(next_hops - prev_hops, std::memory_order_relaxed);
                }
                return false;
            }
        }
    }
}

void dictate_poll_gate_telemetry(const dictate_poll_gate_c *gate,
                                 dictate_poll_gate_telemetry_c *out_telemetry) DICTATE_NONBLOCKING {
    if (!out_telemetry)
        return;
    *out_telemetry = dictate_poll_gate_telemetry_c{};
    if (!gate)
        return;
    const uint64_t state = gate->core.state.load(std::memory_order_acquire);
    out_telemetry->pushed = gate->producer.pushed_samples.load(std::memory_order_relaxed);
    out_telemetry->dropped = gate->producer.dropped_samples.load(std::memory_order_relaxed);
    out_telemetry->consumed = gate->consumer.consumed_samples.load(std::memory_order_relaxed);
    out_telemetry->pending_samples = state & dictate_poll_gate_c::kSamplesMask;
    out_telemetry->scheduled_polls = gate->core.scheduled_polls.load(std::memory_order_relaxed);
    out_telemetry->coalesced_hops = gate->producer.coalesced_hops.load(std::memory_order_relaxed);
    out_telemetry->is_open = (state & dictate_poll_gate_c::kClosed) == 0;
    out_telemetry->is_in_flight = (state & dictate_poll_gate_c::kInFlight) != 0;
}

uint64_t dictate_poll_gate_closed_discarded(const dictate_poll_gate_c *gate) DICTATE_NONBLOCKING {
    if (!gate)
        return 0u;
    return gate->consumer.closed_discarded_samples.load(std::memory_order_relaxed);
}

size_t dictate_consume_pending_samples(dictate_poll_gate_c *gate,
                                       dictate_poll_gate_telemetry_c *out_telemetry) DICTATE_NONBLOCKING {
    if (!gate) {
        if (out_telemetry)
            *out_telemetry = dictate_poll_gate_telemetry_c{};
        return 0;
    }
    uint64_t cur = gate->core.state.load(std::memory_order_acquire);
    for (;;) {
        if (cur & dictate_poll_gate_c::kClosed) {
            if (out_telemetry)
                dictate_poll_gate_telemetry(gate, out_telemetry);
            return 0;
        }
        const uint64_t pending = cur & dictate_poll_gate_c::kSamplesMask;
        const uint64_t next = cur & ~dictate_poll_gate_c::kSamplesMask;
        if (gate->core.state.compare_exchange_weak(cur, next, std::memory_order_acq_rel, std::memory_order_acquire)) {
            if (pending > 0)
                gate->consumer.consumed_samples.fetch_add(pending, std::memory_order_relaxed);
            if (out_telemetry)
                dictate_poll_gate_telemetry(gate, out_telemetry);
            return size_t(pending);
        }
    }
}

bool dictate_poll_gate_poll_finished(dictate_poll_gate_c *gate) DICTATE_NONBLOCKING {
    if (!gate)
        return false;
    const uint64_t hop = gate->core.hop_samples;
    uint64_t cur = gate->core.state.load(std::memory_order_acquire);
    for (;;) {
        if (cur & dictate_poll_gate_c::kClosed) {
            if (gate->core.state.compare_exchange_weak(cur, dictate_poll_gate_c::kClosed, std::memory_order_acq_rel,
                                                       std::memory_order_acquire))
                return false;
            continue;
        }
        const uint64_t samples = cur & dictate_poll_gate_c::kSamplesMask;
        if (samples >= hop) {
            const uint64_t next = dictate_poll_gate_c::kInFlight | samples;
            if (gate->core.state.compare_exchange_weak(cur, next, std::memory_order_acq_rel,
                                                       std::memory_order_acquire)) {
                gate->core.scheduled_polls.fetch_add(1, std::memory_order_relaxed);
                return true;
            }
        } else {
            if (gate->core.state.compare_exchange_weak(cur, samples, std::memory_order_acq_rel,
                                                       std::memory_order_acquire))
                return false;
        }
    }
}

void dictate_poll_gate_close(dictate_poll_gate_c *gate) DICTATE_NONBLOCKING {
    if (!gate)
        return;
    const uint64_t prev = gate->core.state.exchange(dictate_poll_gate_c::kClosed, std::memory_order_acq_rel);
    if (!(prev & dictate_poll_gate_c::kClosed)) {
        const uint64_t unconsumed = prev & dictate_poll_gate_c::kSamplesMask;
        if (unconsumed > 0)
            gate->consumer.closed_discarded_samples.fetch_add(unconsumed, std::memory_order_relaxed);
    }
}

dictate_speech_ring_c *dictate_speech_ring_create(void) {
    return ffi_try_alloc<dictate_speech_ring_c>([] { return std::make_unique<dictate_speech_ring_c>().release(); });
}
void dictate_speech_ring_destroy(dictate_speech_ring_c *ring) { delete ring; }

size_t dictate_speech_ring_push(dictate_speech_ring_c *ring, const float *samples, size_t count,
                                float rms) DICTATE_NONBLOCKING {
    if (!ring || !samples || count == 0)
        return 0;
    const size_t keep = ring->ring.push_sanitized(samples, count);
    if (dictate::detail::is_finite_f32(rms) && rms >= 0.f)
        ring->latest_rms.store(rms, std::memory_order_relaxed);
    return keep;
}

size_t dictate_speech_ring_drain(dictate_speech_ring_c *ring, float *dst, size_t max_samples,
                                 float *out_rms) DICTATE_NONBLOCKING {
    if (out_rms)
        *out_rms = ring ? ring->latest_rms.load(std::memory_order_relaxed) : 0.f;
    return ring ? ring->ring.drain_raw(dst, max_samples) : 0;
}

size_t dictate_speech_ring_dropped(const dictate_speech_ring_c *ring) DICTATE_NONBLOCKING {
    return ring ? ring->ring.dropped() : 0;
}

void dictate_speech_ring_reset(dictate_speech_ring_c *ring) DICTATE_NONBLOCKING {
    if (!ring)
        return;
    ring->ring.discard_all();
    ring->latest_rms.store(0.f, std::memory_order_relaxed);
}


dictate_diag_trace_c *dictate_diag_trace_create(void) {
    return ffi_try_alloc<dictate_diag_trace_c>([] { return std::make_unique<dictate_diag_trace_c>().release(); });
}
void dictate_diag_trace_destroy(dictate_diag_trace_c *trace) { delete trace; }

void dictate_diag_trace_record(dictate_diag_trace_c *trace, uint64_t timestamp_us, dictate_diag_kind_c kind,
                               int32_t arg0, int32_t arg1, const char *tag, uint8_t flags) DICTATE_NONBLOCKING {
    if (!trace)
        return;
    size_t tag_len = 0;
    if (tag) {
        while (tag_len < 31u && tag[tag_len] != '\0')
            ++tag_len;
    }
    trace->ring.record(timestamp_us, to_diag_kind(kind), arg0, arg1,
                       tag ? std::string_view(tag, tag_len) : std::string_view{}, flags);
}

void dictate_diag_trace_clear(dictate_diag_trace_c *trace) DICTATE_NONBLOCKING {
    if (trace)
        trace->ring.clear();
}

uint64_t dictate_diag_trace_total_recorded(const dictate_diag_trace_c *trace) DICTATE_NONBLOCKING {
    return trace ? trace->ring.total_recorded() : 0u;
}

char *dictate_diag_trace_format_json(const dictate_diag_trace_c *trace) {
    if (!trace)
        return nullptr;
    return ffi_try_alloc<char>([&] { return dup_cstr(trace->ring.format_json()); });
}

void dictate_free_string(char *s) { std::free(s); }

dictate_voice_cmd_c *dictate_voice_cmd_create(void) {
    return ffi_try_alloc<dictate_voice_cmd_c>([] { return std::make_unique<dictate_voice_cmd_c>().release(); });
}
void dictate_voice_cmd_destroy(dictate_voice_cmd_c *proc) { delete proc; }

void dictate_voice_cmd_reset(dictate_voice_cmd_c *proc) {
    if (!proc)
        return;
    ffi_try_ignore([&] { proc->processor.reset(); });
}

void dictate_voice_cmd_process(dictate_voice_cmd_c *proc, const char *utf8_text, bool enabled,
                               dictate_voice_edit_c *out_edit) {
    if (!out_edit)
        return;
    *out_edit = {};
    if (!proc || !utf8_text)
        return;
    try {
        VoiceEditGuard guard;
        const VoiceEditAction act = proc->processor.process(utf8_text, enabled);
        guard->erase_utf8_chars = act.erase_utf8_chars;
        guard->erase_utf16_units = act.erase_utf16_units;
        guard->insert_text = dup_cstr(act.insert_text);
        guard->command = to_c_voice_cmd_kind(act.command);
        *out_edit = guard.release();
    } catch (...) {
        *out_edit = {};
    }
}

void dictate_voice_edit_free(dictate_voice_edit_c *edit) {
    if (!edit)
        return;
    std::free(edit->insert_text);
    *edit = {};
}


} // extern "C"
