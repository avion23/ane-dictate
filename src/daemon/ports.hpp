#pragma once
#include "core/sample_window.hpp"
#include "core/types.hpp"
#include "platform/macos.hpp"
#include "platform/recorder.hpp"
#include "platform/wake_signal.hpp"

#include <cerrno>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <limits>
#include <stdexcept>
#include <string_view>
#include <sys/event.h>
#include <utility>
#include <vector>

namespace dictate {

// Lightweight non-owning adapter over Recorder so production runs direct calls while unit tests drive
// EngineActor / Daemon / ClientReactor deterministically without CoreAudio hardware.
struct RecorderPort {
    using OpFn = std::function<bool(std::string_view cmd, SampleWindow::Mode mode, size_t arg,
                                    Recorder::AudioSlice *out_slice, std::vector<float> *out_samples,
                                    size_t *out_count, Recorder::CaptureState *out_state)>;
    using WaitFn = std::function<Recorder::Wake(size_t until_sample, Clock::time_point deadline,
                                                const std::function<bool()> &interrupted)>;

    Recorder *real = nullptr;
    OpFn op;
    WaitFn wait_fn;

    static RecorderPort from_recorder(Recorder &r) noexcept {
        RecorderPort port;
        port.real = &r;
        return port;
    }

    void start(SampleWindow::Mode mode) const {
        if (real) {
            real->start(mode);
            return;
        }
        if (op && !op("start", mode, 0, nullptr, nullptr, nullptr, nullptr))
            throw std::runtime_error("test recorder start failed");
    }

    std::vector<float> stop() const {
        if (real)
            return real->stop();
        std::vector<float> out;
        if (op)
            (void)op("stop", SampleWindow::Mode::unbounded, 0, nullptr, &out, nullptr, nullptr);
        return out;
    }

    void abort() const {
        if (real) {
            real->abort();
            return;
        }
        if (op)
            (void)op("abort", SampleWindow::Mode::unbounded, 0, nullptr, nullptr, nullptr, nullptr);
    }

    Recorder::AudioSlice freeze_slice_from(size_t from) const {
        if (real)
            return real->freeze_slice_from(from);
        Recorder::AudioSlice slice;
        if (op)
            (void)op("freeze_slice_from", SampleWindow::Mode::unbounded, from, &slice, nullptr, nullptr, nullptr);
        return slice;
    }

    void finish_stop() const {
        if (real) {
            real->finish_stop();
            return;
        }
        if (op)
            (void)op("finish_stop", SampleWindow::Mode::unbounded, 0, nullptr, nullptr, nullptr, nullptr);
    }

    Recorder::AudioSlice slice_from(size_t from) const {
        if (real)
            return real->slice_from(from);
        Recorder::AudioSlice slice;
        if (op)
            (void)op("slice_from", SampleWindow::Mode::unbounded, from, &slice, nullptr, nullptr, nullptr);
        return slice;
    }

    struct AudioWindow {
        std::vector<float> owned;
        SampleWindow::AudioView view{};
    };

    AudioWindow view_from(size_t from) const {
        if (real)
            return {{}, real->view_from(from)};
        AudioWindow out;
        auto slice = slice_from(from);
        out.owned = std::move(slice.samples);
        out.view = {out.owned.empty() ? nullptr : out.owned.data(), out.owned.size(), slice.start, slice.end};
        return out;
    }

    size_t drain() const {
        if (real)
            return real->drain();
        return slice_from(std::numeric_limits<size_t>::max()).end;
    }

    void discard_before(size_t abs_sample) const {
        if (real) {
            real->discard_before(abs_sample);
            return;
        }
        if (op)
            (void)op("discard_before", SampleWindow::Mode::unbounded, abs_sample, nullptr, nullptr, nullptr, nullptr);
    }

    Recorder::Wake wait_for(size_t until_sample, Clock::time_point deadline,
                            const std::function<bool()> &interrupted) const {
        if (real)
            return real->wait_for(until_sample, deadline, interrupted);
        if (wait_fn)
            return wait_fn(until_sample, deadline, interrupted);
        return Recorder::Wake::stopped;
    }

    float peak() const noexcept {
        if (real)
            return real->peak();
        size_t milli = 0;
        if (op && op("peak_milli", SampleWindow::Mode::unbounded, 0, nullptr, nullptr, &milli, nullptr))
            return static_cast<float>(milli) / 1000.f;
        return 0.f;
    }

    size_t dropped_samples() const noexcept {
        if (real)
            return real->dropped_samples();
        size_t cnt = 0;
        if (op)
            (void)op("dropped_samples", SampleWindow::Mode::unbounded, 0, nullptr, nullptr, &cnt, nullptr);
        return cnt;
    }

    size_t recovery_count() const noexcept {
        if (real)
            return real->recovery_count();
        size_t cnt = 0;
        if (op)
            (void)op("recovery_count", SampleWindow::Mode::unbounded, 0, nullptr, nullptr, &cnt, nullptr);
        return cnt;
    }

    Recorder::CaptureState capture_state() const noexcept {
        if (real)
            return real->capture_state();
        Recorder::CaptureState st = Recorder::CaptureState::stopped;
        if (op)
            (void)op("capture_state", SampleWindow::Mode::unbounded, 0, nullptr, nullptr, nullptr, &st);
        return st;
    }
};

// Lightweight non-owning adapter over macOS Accessibility trust + text injection so production calls run directly
// while unit tests verify live-session trust transitions and mid-grant buffering without GUI dialogs.
struct LiveOutputPort {
    std::function<bool()> trusted_fn;
    std::function<void()> prompt_fn;
    std::function<void(std::string_view)> type_fn;
    std::function<void(size_t)> erase_fn;
    std::function<TextInjectionMode(size_t, std::string_view)> edit_fn;

    bool is_trusted() const { return trusted_fn ? trusted_fn() : accessibility_trusted(); }

    void prompt_trust() const {
        if (prompt_fn) {
            prompt_fn();
            return;
        }
        (void)prompt_accessibility();
    }

    TextInjectionMode edit(size_t erase_clusters, std::string_view utf8, WakeSignal *modifier_release_wake) const {
        if (edit_fn)
            return edit_fn(erase_clusters, utf8);
        if (erase_fn || type_fn) {
            if (erase_clusters > 0 && erase_fn)
                erase_fn(erase_clusters);
            if (!utf8.empty() && type_fn)
                type_fn(utf8);
            return (erase_clusters > 0 || !utf8.empty()) ? TextInjectionMode::cgevent : TextInjectionMode::none;
        }
        return edit_text(erase_clusters, utf8, modifier_release_wake);
    }
};

// Non-owning trigger for a persistent EVFILT_USER registered on the reactor kqueue (zero extra file descriptors).
struct ReactorWake {
    int kq = -1;
    uintptr_t ident = 0;

    void signal() const noexcept {
        if (kq < 0)
            return;
        struct kevent ev {};
        EV_SET(&ev, ident, EVFILT_USER, 0, NOTE_TRIGGER, 0, nullptr);
        while (kevent(kq, &ev, 1, nullptr, 0, nullptr) < 0 && errno == EINTR) {
        }
    }
};

} // namespace dictate
