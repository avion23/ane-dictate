#pragma once
#include "platform/hud.hpp"

#include <cstdint>
#include <optional>
#include <string_view>

namespace dictate {

enum class SessionState : uint8_t {
    idle,
    socket_recording,
    live_active,
    live_finalizing,
};

enum class SessionEvent : uint8_t {
    socket_start,
    socket_stop,
    live_start,
    live_begin_finalize,
    live_finish_complete,
    live_cancel,
    abort,
};

// Pure value effects returned by DaemonSessionFSM::transition (<= 64 bytes, no heap allocation).
struct SessionEffects {
    bool accepted = false;
    bool start_socket = false;
    bool stop_socket = false;
    bool start_live = false;
    bool stop_live = false;
    bool abort_all = false;
    std::optional<HudState> hud_set{};
    std::optional<bool> hud_session_active{};
    std::string_view error{};
};

// Single-owner finite-state machine governing recorder ownership and HUD session lifecycle across
// socket clients (START/STOP/ABORT) and hotkey-driven live dictation.
class DaemonSessionFSM {
    SessionState state_ = SessionState::idle;
    uint64_t transitions_ = 0;
    std::optional<SessionEvent> last_event_{};

    static SessionEffects reject(std::string_view error, std::optional<HudState> hud = std::nullopt) {
        SessionEffects fx{};
        fx.hud_set = hud;
        fx.error = error;
        return fx;
    }

    void record_transition(SessionState next, SessionEvent event) noexcept {
        state_ = next;
        ++transitions_;
        last_event_ = event;
    }

    SessionEffects abort_to_idle() {
        record_transition(SessionState::idle, SessionEvent::abort);
        SessionEffects fx{};
        fx.accepted = true;
        fx.abort_all = true;
        fx.hud_set = HudState::hidden;
        fx.hud_session_active = false;
        return fx;
    }

  public:
    SessionState state() const noexcept { return state_; }
    uint64_t transitions() const noexcept { return transitions_; }
    std::optional<SessionEvent> last_event() const noexcept { return last_event_; }
    bool is_recording() const noexcept { return state_ != SessionState::idle; }
    bool is_live() const noexcept {
        return state_ == SessionState::live_active || state_ == SessionState::live_finalizing;
    }

    SessionEffects transition(SessionEvent event) {
        switch (state_) {
        case SessionState::idle:
            switch (event) {
            case SessionEvent::socket_start: {
                record_transition(SessionState::socket_recording, event);
                SessionEffects fx{};
                fx.accepted = true;
                fx.start_socket = true;
                return fx;
            }
            case SessionEvent::socket_stop:
                return reject("not recording");
            case SessionEvent::live_start: {
                record_transition(SessionState::live_active, event);
                SessionEffects fx{};
                fx.accepted = true;
                fx.start_live = true;
                fx.hud_set = HudState::listening;
                fx.hud_session_active = true;
                return fx;
            }
            case SessionEvent::live_begin_finalize:
            case SessionEvent::live_cancel:
                return reject("live dictation is not active");
            case SessionEvent::live_finish_complete:
                return reject("live dictation is not finalizing");
            case SessionEvent::abort: {
                SessionEffects fx{};
                fx.accepted = true;
                return fx;
            }
            }
            break;

        case SessionState::socket_recording:
            switch (event) {
            case SessionEvent::socket_start:
                return reject("already recording");
            case SessionEvent::socket_stop: {
                record_transition(SessionState::idle, event);
                SessionEffects fx{};
                fx.accepted = true;
                fx.stop_socket = true;
                return fx;
            }
            case SessionEvent::live_start:
                return reject("Recorder busy", HudState::error);
            case SessionEvent::live_begin_finalize:
            case SessionEvent::live_cancel:
                return reject("live dictation is not active");
            case SessionEvent::live_finish_complete:
                return reject("live dictation is not finalizing");
            case SessionEvent::abort:
                return abort_to_idle();
            }
            break;

        case SessionState::live_active:
            switch (event) {
            case SessionEvent::socket_start:
                return reject("already recording");
            case SessionEvent::socket_stop:
                return reject("live dictation is running; stop it with the hotkey");
            case SessionEvent::live_start:
                return reject("live dictation already active");
            case SessionEvent::live_begin_finalize: {
                record_transition(SessionState::live_finalizing, event);
                SessionEffects fx{};
                fx.accepted = true;
                fx.stop_live = true;
                fx.hud_set = HudState::finalizing;
                return fx;
            }
            case SessionEvent::live_finish_complete:
                return reject("live dictation is not finalizing");
            case SessionEvent::live_cancel: {
                record_transition(SessionState::idle, event);
                SessionEffects fx{};
                fx.accepted = true;
                fx.abort_all = true;
                fx.hud_set = HudState::cancelled;
                fx.hud_session_active = false;
                return fx;
            }
            case SessionEvent::abort:
                return abort_to_idle();
            }
            break;

        case SessionState::live_finalizing:
            switch (event) {
            case SessionEvent::socket_start:
                return reject("already recording");
            case SessionEvent::socket_stop:
                return reject("live dictation is running; stop it with the hotkey");
            case SessionEvent::live_start:
                return reject("live dictation already active");
            case SessionEvent::live_begin_finalize:
                return reject("live dictation already finalizing");
            case SessionEvent::live_finish_complete: {
                record_transition(SessionState::idle, event);
                SessionEffects fx{};
                fx.accepted = true;
                fx.hud_set = HudState::committing;
                fx.hud_session_active = false;
                return fx;
            }
            case SessionEvent::live_cancel: {
                record_transition(SessionState::idle, event);
                SessionEffects fx{};
                fx.accepted = true;
                fx.abort_all = true;
                fx.hud_set = HudState::cancelled;
                fx.hud_session_active = false;
                return fx;
            }
            case SessionEvent::abort:
                return abort_to_idle();
            }
            break;
        }
        return reject("invalid session state");
    }
};

} // namespace dictate
