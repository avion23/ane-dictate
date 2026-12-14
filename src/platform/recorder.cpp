#include "platform/recorder.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstdint>
#include <stdexcept>
#include <string>

namespace dictate {
namespace {
// 10 x 16 ms (256 samples). MacBook Pro CoreAudio DMA bursts arrive in 64 ms (1,024-sample = 4 x 256) quanta and
// FastConformer frames span 80 ms (1,280 = 5 x 256), so 256-sample buffers flush every burst with zero remainder.
constexpr size_t buffers = audio::capture_buffer_count, buffer_samples = audio::capture_buffer_samples;
constexpr auto route_retry_interval = std::chrono::milliseconds(150);
constexpr auto route_recovery_grace = std::chrono::milliseconds(5000);

constexpr AudioObjectPropertyAddress addr_default_input{
    kAudioHardwarePropertyDefaultInputDevice, kAudioObjectPropertyScopeGlobal, kAudioObjectPropertyElementMain};
constexpr AudioObjectPropertyAddress addr_service_restarted{
    kAudioHardwarePropertyServiceRestarted, kAudioObjectPropertyScopeGlobal, kAudioObjectPropertyElementMain};
constexpr AudioObjectPropertyAddress addr_nominal_rate{
    kAudioDevicePropertyNominalSampleRate, kAudioObjectPropertyScopeGlobal, kAudioObjectPropertyElementMain};
constexpr AudioObjectPropertyAddress addr_device_alive{
    kAudioDevicePropertyDeviceIsAlive, kAudioObjectPropertyScopeGlobal, kAudioObjectPropertyElementMain};

void check(OSStatus status, const char *what) {
    if (status != noErr)
        throw std::runtime_error(std::string(what) + " failed (OSStatus " + std::to_string(status) + ")");
}

AudioDeviceID current_default_input_device() {
    AudioDeviceID dev = kAudioObjectUnknown;
    UInt32 size = sizeof(dev);
    if (AudioObjectGetPropertyData(kAudioObjectSystemObject, &addr_default_input, 0, nullptr, &size, &dev) != noErr)
        return kAudioObjectUnknown;
    return dev;
}

std::string format_route_events(uint32_t bits) {
    std::string out;
    const auto add = [&](uint32_t flag, const char *name) {
        if ((bits & flag) == 0)
            return;
        if (!out.empty())
            out += ',';
        out += name;
    };
    add(Recorder::route_default_device, "default-device");
    add(Recorder::route_sample_rate, "sample-rate");
    add(Recorder::route_device_died, "device-disconnected");
    add(Recorder::route_queue_stopped, "queue-stopped");
    add(Recorder::route_service_restarted, "coreaudiod-restarted");
    add(Recorder::route_enqueue_failed, "enqueue-failed");
    return out.empty() ? "unknown" : out;
}

constexpr bool accepts_recovery_state(Recorder::CaptureState st) noexcept {
    return st == Recorder::CaptureState::running || st == Recorder::CaptureState::starting ||
           st == Recorder::CaptureState::recovering;
}
} // namespace

void Recorder::Close::operator()(AudioQueueRef queue) const {
    // Synchronous: returns after the last callback, so nothing touches the Recorder afterwards.
    AudioQueueStop(queue, true);
    AudioQueueDispose(queue, true);
}

Recorder::IngestResult Recorder::ingest_f32(const float *samples, size_t n) noexcept DICTATE_NONBLOCKING {
    IngestResult res{};
    if (!samples || n == 0)
        return res;
    constexpr size_t chunk_cap = 512;
    // Preserve +24 dBFS of linear pre-HPF headroom so sub-80 Hz breath plosives and DC offsets are stripped by the
    // 2nd-order Butterworth filter before clamping, while bounding pathological virtual-driver spikes and NaN/Inf.
    constexpr double max_pre_hpf = 16.0;
    std::array<float, chunk_cap> filtered{};
    float buf_peak = 0.f;
    for (size_t off = 0; off < n; off += chunk_cap) {
        const size_t rem = n - off;
        const size_t chunk = rem < chunk_cap ? rem : chunk_cap;
        for (size_t i = 0; i < chunk; ++i) {
            const float raw = samples[off + i];
            double x = 0.0;
            if (detail::is_finite_f32(raw)) {
                const double d = double(raw);
                x = d < -max_pre_hpf ? -max_pre_hpf : (d > max_pre_hpf ? max_pre_hpf : d);
            }
            const float s = filter_.process(x);
            filtered[i] = s;
            res.sum_sq += double(s) * double(s);
            const float mag = s < 0.f ? -s : s;
            if (mag > buf_peak)
                buf_peak = mag;
        }
        const size_t kept = ring_.push_sanitized(filtered.data(), chunk);
        res.kept += kept;
        if (kept > 0) {
            const size_t total = produced_.fetch_add(kept, std::memory_order_seq_cst) + kept;
            if (total >= wake_at_.load(std::memory_order_seq_cst) &&
                wake_at_.exchange(no_waiter, std::memory_order_acq_rel) != no_waiter) {
                res.wake = true;
            }
        }
    }
    float cur = peak_.load(std::memory_order_relaxed);
    while (buf_peak > cur && !peak_.compare_exchange_weak(cur, buf_peak, std::memory_order_relaxed)) {
    }
    return res;
}

Recorder::IngestResult Recorder::ingest_pcm16(const int16_t *pcm, size_t n) noexcept DICTATE_NONBLOCKING {
    IngestResult res{};
    if (!pcm || n == 0)
        return res;
    constexpr size_t chunk_cap = 512;
    std::array<float, chunk_cap> filtered{};
    float buf_peak = 0.f;
    for (size_t off = 0; off < n; off += chunk_cap) {
        const size_t rem = n - off;
        const size_t chunk = rem < chunk_cap ? rem : chunk_cap;
        for (size_t i = 0; i < chunk; ++i) {
            const float s = filter_.process(double(pcm[off + i]) / 32768.0);
            filtered[i] = s;
            res.sum_sq += double(s) * double(s);
            const float mag = s < 0.f ? -s : s;
            if (mag > buf_peak)
                buf_peak = mag;
        }
        // Keep iterating even on ring overflow so filter_ remains continuous, sum_sq/peak cover all n samples,
        // and ring_.dropped() counts every dropped sample across multi-chunk buffers.
        const size_t kept = ring_.push_sanitized(filtered.data(), chunk);
        res.kept += kept;
        if (kept > 0) {
            const size_t total = produced_.fetch_add(kept, std::memory_order_seq_cst) + kept;
            // Only a waiter whose sample has arrived is woken: one signal per tick, not one per 16 ms buffer.
            if (total >= wake_at_.load(std::memory_order_seq_cst) &&
                wake_at_.exchange(no_waiter, std::memory_order_acq_rel) != no_waiter) {
                res.wake = true;
            }
        }
    }
    float cur = peak_.load(std::memory_order_relaxed);
    while (buf_peak > cur && !peak_.compare_exchange_weak(cur, buf_peak, std::memory_order_relaxed)) {
    }
    return res;
}

void Recorder::on_input(void *self, AudioQueueRef queue, AudioQueueBufferRef buffer, const AudioTimeStamp *, UInt32,
                        const AudioStreamPacketDescription *) {
    auto &r = *static_cast<Recorder *>(self);
    if (!buffer || !buffer->mAudioData || r.state_.load(std::memory_order_acquire) != CaptureState::running)
        return;
    const auto *samples = static_cast<const float *>(buffer->mAudioData);
    const size_t n = buffer->mAudioDataByteSize / sizeof(float);
    const IngestResult res = r.ingest_f32(samples, n);
    if (res.wake && r.wake_)
        r.wake_->signal();
    if (n > 0)
        r.dispatch_level(float(std::sqrt(res.sum_sq / double(n))));
    if (r.state_.load(std::memory_order_acquire) == CaptureState::running) {
        const OSStatus rc = AudioQueueEnqueueBuffer(queue, buffer, 0, nullptr);
        if (rc != noErr && r.state_.load(std::memory_order_acquire) == CaptureState::running)
            r.request_recovery(route_enqueue_failed);
    }
}

void Recorder::on_queue_property(void *self, AudioQueueRef queue, AudioQueuePropertyID property) {
    if (property != kAudioQueueProperty_IsRunning)
        return;
    auto &r = *static_cast<Recorder *>(self);
    if (!accepts_recovery_state(r.state_.load(std::memory_order_acquire)))
        return;
    UInt32 is_running = 0;
    UInt32 size = sizeof(is_running);
    if (AudioQueueGetProperty(queue, kAudioQueueProperty_IsRunning, &is_running, &size) == noErr && is_running == 0)
        r.request_recovery(route_queue_stopped);
}

OSStatus Recorder::on_system_property(AudioObjectID, UInt32 count, const AudioObjectPropertyAddress *addresses,
                                      void *self) {
    auto &r = *static_cast<Recorder *>(self);
    uint32_t bits = route_none;
    for (UInt32 i = 0; i < count; ++i) {
        if (addresses[i].mSelector == kAudioHardwarePropertyDefaultInputDevice)
            bits |= route_default_device;
        else if (addresses[i].mSelector == kAudioHardwarePropertyServiceRestarted)
            bits |= route_service_restarted;
    }
    if (bits != route_none)
        r.request_recovery(bits);
    return noErr;
}

OSStatus Recorder::on_device_property(AudioObjectID device, UInt32 count, const AudioObjectPropertyAddress *addresses,
                                      void *self) {
    auto &r = *static_cast<Recorder *>(self);
    uint32_t bits = route_none;
    for (UInt32 i = 0; i < count; ++i) {
        if (addresses[i].mSelector == kAudioDevicePropertyNominalSampleRate) {
            bits |= route_sample_rate;
        } else if (addresses[i].mSelector == kAudioDevicePropertyDeviceIsAlive) {
            UInt32 alive = 1;
            UInt32 size = sizeof(alive);
            if (AudioObjectGetPropertyData(device, &addr_device_alive, 0, nullptr, &size, &alive) != noErr ||
                alive == 0) {
                bits |= route_device_died;
            }
        }
    }
    if (bits != route_none)
        r.request_recovery(bits);
    return noErr;
}

void Recorder::request_recovery(uint32_t event_bits) noexcept {
    if (!accepts_recovery_state(state_.load(std::memory_order_acquire)))
        return;
    recovery_flags_.fetch_or(event_bits, std::memory_order_release);
    if (wake_)
        wake_->signal();
}

void Recorder::install_system_listeners() {
    if (system_listeners_installed_)
        return;
    (void)AudioObjectAddPropertyListener(kAudioObjectSystemObject, &addr_default_input, &on_system_property, this);
    (void)AudioObjectAddPropertyListener(kAudioObjectSystemObject, &addr_service_restarted, &on_system_property, this);
    system_listeners_installed_ = true;
}

void Recorder::remove_system_listeners() {
    if (!system_listeners_installed_)
        return;
    (void)AudioObjectRemovePropertyListener(kAudioObjectSystemObject, &addr_default_input, &on_system_property, this);
    (void)AudioObjectRemovePropertyListener(kAudioObjectSystemObject, &addr_service_restarted, &on_system_property,
                                            this);
    system_listeners_installed_ = false;
}

void Recorder::watch_default_device() {
    unwatch_device();
    const AudioDeviceID dev = current_default_input_device();
    if (dev == kAudioObjectUnknown)
        return;
    (void)AudioObjectAddPropertyListener(dev, &addr_nominal_rate, &on_device_property, this);
    (void)AudioObjectAddPropertyListener(dev, &addr_device_alive, &on_device_property, this);
    watched_device_ = dev;
}

void Recorder::unwatch_device() {
    if (watched_device_ == kAudioObjectUnknown)
        return;
    (void)AudioObjectRemovePropertyListener(watched_device_, &addr_nominal_rate, &on_device_property, this);
    (void)AudioObjectRemovePropertyListener(watched_device_, &addr_device_alive, &on_device_property, this);
    watched_device_ = kAudioObjectUnknown;
}

void Recorder::open_queue() {
    AudioStreamBasicDescription format{};
    format.mSampleRate = sample_rate;
    format.mFormatID = kAudioFormatLinearPCM;
    format.mFormatFlags = kLinearPCMFormatFlagIsFloat | kLinearPCMFormatFlagIsPacked;
    format.mBitsPerChannel = 32;
    format.mChannelsPerFrame = 1;
    format.mBytesPerFrame = format.mBytesPerPacket = sizeof(float);
    format.mFramesPerPacket = 1;
    AudioQueueRef queue = nullptr;
    check(AudioQueueNewInput(&format, on_input, this, nullptr, nullptr, 0, &queue), "AudioQueueNewInput");
    queue_.reset(queue);
    (void)AudioQueueAddPropertyListener(queue, kAudioQueueProperty_IsRunning, &on_queue_property, this);
    for (size_t i = 0; i < buffers; ++i) {
        AudioQueueBufferRef buffer = nullptr;
        check(AudioQueueAllocateBuffer(queue, buffer_samples * sizeof(float), &buffer), "AudioQueueAllocateBuffer");
        check(AudioQueueEnqueueBuffer(queue, buffer, 0, nullptr), "AudioQueueEnqueueBuffer");
    }
    install_system_listeners();
    watch_default_device();
}

void Recorder::teardown_queue() {
    unwatch_device();
    remove_system_listeners();
    if (queue_)
        (void)AudioQueueRemovePropertyListener(queue_.get(), kAudioQueueProperty_IsRunning, &on_queue_property, this);
    queue_.reset();
}

void Recorder::start(SampleWindow::Mode mode) {
    CaptureState expected = CaptureState::stopped;
    if (!state_.compare_exchange_strong(expected, CaptureState::starting, std::memory_order_seq_cst))
        throw std::runtime_error("already recording");
    ring_.discard_all();
    // Reserved here so consumer drains do not reallocate on small ticks.
    samples_.reset(mode, mode == SampleWindow::Mode::sliding_window ? audio::window_cap_samples : 0);
    produced_.store(0, std::memory_order_release);
    wake_at_.store(no_waiter, std::memory_order_release);
    filter_.reset();
    peak_.store(0.f, std::memory_order_relaxed);
    recovery_flags_.store(route_none, std::memory_order_release);
    recovery_count_.store(0, std::memory_order_relaxed);
    try {
        open_queue();
        state_.store(CaptureState::running, std::memory_order_seq_cst);
        stopped_wake_.signal();
        check(AudioQueueStart(queue_.get(), nullptr), "AudioQueueStart");
    } catch (...) {
        // If open_queue() failed while still in `starting`, tear down directly on this owner thread so close() never
        // races with or waits on our own `starting` state.
        if (state_.load(std::memory_order_acquire) == CaptureState::starting) {
            teardown_queue();
            ring_.discard_all();
            (void)samples_.take_from(0);
            state_.store(CaptureState::stopped, std::memory_order_seq_cst);
            stopped_wake_.signal();
            if (wake_)
                wake_->signal();
        } else {
            close();
        }
        throw;
    }
}

void Recorder::close() {
    for (;;) {
        CaptureState cur = state_.load(std::memory_order_acquire);
        switch (cur) {
        case CaptureState::stopped:
            // Serialize consumer-side ring/window teardown through `stopping` so concurrent abort()/finish_stop()
            // never mutate SampleWindow::samples_ simultaneously.
            if (state_.compare_exchange_weak(cur, CaptureState::stopping, std::memory_order_seq_cst)) {
                ring_.discard_all();
                (void)samples_.take_from(0);
                state_.store(CaptureState::stopped, std::memory_order_seq_cst);
                stopped_wake_.signal();
                if (wake_)
                    wake_->signal();
                return;
            }
            break;
        case CaptureState::running:
        case CaptureState::frozen:
            if (state_.compare_exchange_weak(cur, CaptureState::stopping, std::memory_order_seq_cst)) {
                recovery_flags_.store(route_none, std::memory_order_release);
                if (wake_)
                    wake_->signal(); // a waiter learns that no more audio comes
                teardown_queue();
                ring_.discard_all();
                (void)samples_.take_from(0);
                state_.store(CaptureState::stopped, std::memory_order_seq_cst);
                stopped_wake_.signal();
                if (wake_)
                    wake_->signal();
                return;
            }
            break;
        case CaptureState::recovering:
            // Consumer thread inside wait_for() owns queue_ teardown/reopen; signal it to stop cleanly, then wait
            // until it completes teardown and publishes CaptureState::stopped.
            if (state_.compare_exchange_weak(cur, CaptureState::stopping, std::memory_order_seq_cst)) {
                recovery_flags_.store(route_none, std::memory_order_release);
                if (wake_)
                    wake_->signal();
            }
            break;
        case CaptureState::starting:
        case CaptureState::stopping:
            // Another thread currently owns queue_ setup or teardown. Signal the consumer wake and block on
            // stopped_wake_ (zero polling) until the owning thread leaves starting/stopping.
            if (wake_)
                wake_->signal();
            stopped_wake_.wait();
            break;
        }
    }
}

void Recorder::interrupt() {
    std::atomic_thread_fence(std::memory_order_seq_cst);
    if (wake_)
        wake_->signal();
}

std::optional<Recorder::Wake> Recorder::recover_route(std::chrono::steady_clock::time_point deadline,
                                                      const std::function<bool()> &interrupted) {
    CaptureState expected = CaptureState::running;
    if (!state_.compare_exchange_strong(expected, CaptureState::recovering, std::memory_order_seq_cst)) {
        return state_.load(std::memory_order_seq_cst) == CaptureState::running ? std::nullopt
                                                                               : std::optional<Wake>(Wake::stopped);
    }

    uint32_t reasons = route_none;
    for (;;) {
        reasons |= recovery_flags_.exchange(route_none, std::memory_order_acq_rel);
        teardown_queue();
        filter_.reset(); // 20 ms linear fade-in eliminates click/pop on new ADC / Bluetooth HFP link

        if (state_.load(std::memory_order_seq_cst) != CaptureState::recovering) {
            state_.store(CaptureState::stopped, std::memory_order_seq_cst);
            stopped_wake_.signal();
            if (wake_)
                wake_->signal();
            return Wake::stopped;
        }
        if (interrupted()) {
            // Preserve any samples recorded so far: if caller is stopping, freeze_slice_from() will drain them;
            // if caller was only handling a socket RPC, keep the pending flag so the next wait_for() resumes recovery.
            recovery_flags_.fetch_or(reasons ? reasons : route_default_device, std::memory_order_release);
            CaptureState rec = CaptureState::recovering;
            if (!state_.compare_exchange_strong(rec, CaptureState::running, std::memory_order_seq_cst)) {
                state_.store(CaptureState::stopped, std::memory_order_seq_cst);
                stopped_wake_.signal();
                if (wake_)
                    wake_->signal();
                return Wake::stopped;
            }
            return Wake::interrupted;
        }

        bool transitioned_to_running = false;
        try {
            open_queue();
            CaptureState rec = CaptureState::recovering;
            if (!state_.compare_exchange_strong(rec, CaptureState::running, std::memory_order_seq_cst)) {
                teardown_queue();
                state_.store(CaptureState::stopped, std::memory_order_seq_cst);
                stopped_wake_.signal();
                if (wake_)
                    wake_->signal();
                return Wake::stopped;
            }
            transitioned_to_running = true;
            check(AudioQueueStart(queue_.get(), nullptr), "AudioQueueStart");
            recovery_count_.fetch_add(1, std::memory_order_relaxed);
            std::fprintf(stderr, "ane-dictate: audio input route recovered (%s)\n",
                         format_route_events(reasons).c_str());
            return std::nullopt;
        } catch (const std::exception &e) {
            // Re-enter recovering if AudioQueueStart failed after transitioning to running. If another thread
            // already transitioned running -> stopping/frozen, it now owns teardown_queue() and state_.
            if (transitioned_to_running) {
                CaptureState cur = CaptureState::running;
                if (!state_.compare_exchange_strong(cur, CaptureState::recovering, std::memory_order_seq_cst))
                    return Wake::stopped;
            }
            teardown_queue();
            if (state_.load(std::memory_order_seq_cst) != CaptureState::recovering) {
                state_.store(CaptureState::stopped, std::memory_order_seq_cst);
                stopped_wake_.signal();
                if (wake_)
                    wake_->signal();
                return Wake::stopped;
            }
            const auto now = std::chrono::steady_clock::now();
            if (now >= deadline) {
                std::fprintf(stderr, "ane-dictate: audio input route recovery timed out (%s): %s\n",
                             format_route_events(reasons).c_str(), e.what());
                recovery_flags_.fetch_or(reasons ? reasons : route_default_device, std::memory_order_release);
                CaptureState rec = CaptureState::recovering;
                if (!state_.compare_exchange_strong(rec, CaptureState::running, std::memory_order_seq_cst)) {
                    state_.store(CaptureState::stopped, std::memory_order_seq_cst);
                    stopped_wake_.signal();
                    if (wake_)
                        wake_->signal();
                    return Wake::stopped;
                }
                return Wake::timeout;
            }
            const auto retry_at = std::min(deadline, now + route_retry_interval);
            if (wake_)
                (void)wake_->wait_until(retry_at);
        }
    }
}

Recorder::Wake Recorder::wait_for(size_t until_sample, std::chrono::steady_clock::time_point deadline,
                                  const std::function<bool()> &interrupted) {
    const auto now_entry = std::chrono::steady_clock::now();
    const bool unbounded_deadline = (deadline == std::chrono::steady_clock::time_point::max());
    const auto budget = (!unbounded_deadline && deadline > now_entry)
                            ? (deadline - now_entry)
                            : std::chrono::steady_clock::duration::zero();
    for (;;) {
        if (interrupted())
            return Wake::interrupted;
        if (state_.load(std::memory_order_seq_cst) != CaptureState::running)
            return Wake::stopped;
        if (recovery_flags_.load(std::memory_order_acquire) != route_none) {
            // Refresh the recovery and post-recovery deadlines (to at least 5.0 s on standard >= 1 s waits) so an
            // AirPods A2DP -> HFP profile switch or sleep/wake occurring late in a wait slice never starves reopen.
            constexpr auto min_rec_grace =
                std::chrono::duration_cast<std::chrono::steady_clock::duration>(route_recovery_grace);
            const auto rec_budget = budget >= std::chrono::seconds(1) ? std::max(budget, min_rec_grace) : budget;
            auto rec_deadline = deadline;
            if (!unbounded_deadline && rec_budget > std::chrono::steady_clock::duration::zero()) {
                const auto now = std::chrono::steady_clock::now();
                constexpr auto max_tp = std::chrono::steady_clock::time_point::max();
                rec_deadline = (now >= max_tp - rec_budget) ? max_tp : (now + rec_budget);
            }
            if (const auto terminal = recover_route(rec_deadline, interrupted))
                return *terminal;
            if (!unbounded_deadline && rec_budget > std::chrono::steady_clock::duration::zero()) {
                const auto now = std::chrono::steady_clock::now();
                constexpr auto max_tp = std::chrono::steady_clock::time_point::max();
                deadline = (now >= max_tp - rec_budget) ? max_tp : (now + rec_budget);
            }
            continue;
        }
        if (produced_.load(std::memory_order_seq_cst) >= until_sample)
            return Wake::audio;

        wake_at_.store(until_sample, std::memory_order_seq_cst);
        if (interrupted()) {
            wake_at_.store(no_waiter, std::memory_order_relaxed);
            return Wake::interrupted;
        }
        if (state_.load(std::memory_order_seq_cst) != CaptureState::running) {
            wake_at_.store(no_waiter, std::memory_order_relaxed);
            return Wake::stopped;
        }
        if (recovery_flags_.load(std::memory_order_acquire) != route_none) {
            wake_at_.store(no_waiter, std::memory_order_relaxed);
            continue;
        }
        if (produced_.load(std::memory_order_seq_cst) >= until_sample) {
            wake_at_.store(no_waiter, std::memory_order_relaxed);
            return Wake::audio;
        }

        const bool signalled = wake_ ? wake_->wait_until(deadline) : false;
        wake_at_.store(no_waiter, std::memory_order_relaxed);
        if (!signalled) {
            if (interrupted())
                return Wake::interrupted;
            if (state_.load(std::memory_order_seq_cst) != CaptureState::running)
                return Wake::stopped;
            if (produced_.load(std::memory_order_seq_cst) >= until_sample)
                return Wake::audio;
            if (recovery_flags_.load(std::memory_order_acquire) != route_none)
                continue;
            return Wake::timeout;
        }
    }
}

std::vector<float> Recorder::stop_from(size_t from) { return stop_slice_from(from).samples; }

Recorder::AudioSlice Recorder::freeze_slice_from(size_t from) {
    CaptureState expected = CaptureState::running;
    if (!state_.compare_exchange_strong(expected, CaptureState::stopping, std::memory_order_seq_cst))
        return {};
    if (wake_)
        wake_->signal();
    drain_ring();
    const size_t start = std::max(from, samples_.base());
    const size_t end = samples_.end();
    AudioSlice slice{samples_.take_from(from), start, end};
    state_.store(CaptureState::frozen, std::memory_order_seq_cst);
    stopped_wake_.signal();
    return slice;
}

void Recorder::finish_stop() { close(); }

Recorder::AudioSlice Recorder::stop_slice_from(size_t from) {
    CaptureState expected = CaptureState::running;
    if (!state_.compare_exchange_strong(expected, CaptureState::stopping, std::memory_order_seq_cst)) {
        close();
        return {};
    }
    recovery_flags_.store(route_none, std::memory_order_release);
    if (wake_)
        wake_->signal();
    teardown_queue();
    drain_ring();
    const size_t start = std::max(from, samples_.base());
    const size_t end = samples_.end();
    AudioSlice slice{samples_.take_from(from), start, end};
    ring_.discard_all();
    state_.store(CaptureState::stopped, std::memory_order_seq_cst);
    stopped_wake_.signal();
    if (wake_)
        wake_->signal();
    return slice;
}

std::vector<float> Recorder::snapshot(size_t from) const {
    drain_ring();
    return samples_.snapshot(from);
}

Recorder::AudioSlice Recorder::slice_from(size_t from) const {
    drain_ring();
    return {samples_.snapshot(from), std::max(from, samples_.base()), samples_.end()};
}

Recorder::AudioView Recorder::view_from(size_t from) const {
    drain_ring();
    return samples_.view_from(from);
}

size_t Recorder::drain() const {
    drain_ring();
    return samples_.end();
}

void Recorder::discard_before(size_t abs_sample) {
    drain_ring();
    samples_.discard_before(abs_sample);
}

void Recorder::abort() { close(); }
} // namespace dictate
