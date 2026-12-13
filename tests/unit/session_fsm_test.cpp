#include "daemon/session_fsm.hpp"

#include <array>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <queue>
#include <set>

using dictate::DaemonSessionFSM;
using dictate::HudState;
using dictate::SessionEffects;
using dictate::SessionEvent;
using dictate::SessionState;

namespace {
int failures = 0;

void check(bool ok, const char *what) {
    if (ok)
        return;
    std::fprintf(stderr, "FAIL: %s\n", what);
    ++failures;
}

void check_rejected(DaemonSessionFSM &fsm, SessionState expected_state, SessionEvent event, const char *what) {
    const SessionEffects fx = fsm.transition(event);
    check(!fx.accepted && !fx.start_socket && !fx.stop_socket && !fx.start_live && !fx.stop_live && !fx.abort_all &&
              !fx.hud_session_active.has_value() && !fx.error.empty() && fsm.state() == expected_state,
          what);
}
} // namespace

int main() {
    static_assert(sizeof(SessionEffects) <= 64, "SessionEffects should stay a small value POD");

    // 1. Socket lifecycle: idle -> socket_recording -> idle
    {
        DaemonSessionFSM fsm;
        check(fsm.state() == SessionState::idle && !fsm.is_recording() && !fsm.is_live(), "starts idle");

        const auto s1 = fsm.transition(SessionEvent::socket_start);
        check(s1.accepted && s1.start_socket && !s1.stop_socket && !s1.start_live && !s1.stop_live && !s1.abort_all &&
                  !s1.hud_set.has_value() && !s1.hud_session_active.has_value() &&
                  fsm.state() == SessionState::socket_recording && fsm.is_recording() && !fsm.is_live(),
              "idle + socket_start -> socket_recording");

        // Invalid events while socket_recording
        check_rejected(fsm, SessionState::socket_recording, SessionEvent::socket_start,
                       "socket_recording rejects socket_start");
        const auto live_while_sock = fsm.transition(SessionEvent::live_start);
        check(!live_while_sock.accepted && live_while_sock.hud_set == HudState::error &&
                  !live_while_sock.hud_session_active.has_value() && fsm.state() == SessionState::socket_recording,
              "socket_recording rejects live_start with error HUD");
        check_rejected(fsm, SessionState::socket_recording, SessionEvent::live_begin_finalize,
                       "socket_recording rejects live_begin_finalize");
        check_rejected(fsm, SessionState::socket_recording, SessionEvent::live_finish_complete,
                       "socket_recording rejects live_finish_complete");
        check_rejected(fsm, SessionState::socket_recording, SessionEvent::live_cancel,
                       "socket_recording rejects live_cancel");

        const auto s2 = fsm.transition(SessionEvent::socket_stop);
        check(s2.accepted && s2.stop_socket && !s2.start_socket && fsm.state() == SessionState::idle &&
                  !fsm.is_recording(),
              "socket_recording + socket_stop -> idle");
    }

    // 2. Live lifecycle: idle -> live_active -> live_finalizing -> idle
    {
        DaemonSessionFSM fsm;
        const auto l1 = fsm.transition(SessionEvent::live_start);
        check(l1.accepted && l1.start_live && l1.hud_set == HudState::listening && l1.hud_session_active == true &&
                  fsm.state() == SessionState::live_active && fsm.is_recording() && fsm.is_live(),
              "idle + live_start -> live_active");

        check_rejected(fsm, SessionState::live_active, SessionEvent::socket_start, "live_active rejects socket_start");
        check_rejected(fsm, SessionState::live_active, SessionEvent::socket_stop, "live_active rejects socket_stop");
        check_rejected(fsm, SessionState::live_active, SessionEvent::live_start, "live_active rejects live_start");
        check_rejected(fsm, SessionState::live_active, SessionEvent::live_finish_complete,
                       "live_active rejects live_finish_complete");

        const auto l2 = fsm.transition(SessionEvent::live_begin_finalize);
        check(l2.accepted && l2.stop_live && l2.hud_set == HudState::finalizing && !l2.hud_session_active.has_value() &&
                  fsm.state() == SessionState::live_finalizing && fsm.is_recording() && fsm.is_live(),
              "live_active + live_begin_finalize -> live_finalizing");

        check_rejected(fsm, SessionState::live_finalizing, SessionEvent::socket_start,
                       "live_finalizing rejects socket_start");
        check_rejected(fsm, SessionState::live_finalizing, SessionEvent::socket_stop,
                       "live_finalizing rejects socket_stop");
        check_rejected(fsm, SessionState::live_finalizing, SessionEvent::live_start,
                       "live_finalizing rejects live_start");
        check_rejected(fsm, SessionState::live_finalizing, SessionEvent::live_begin_finalize,
                       "live_finalizing rejects live_begin_finalize");

        const auto l3 = fsm.transition(SessionEvent::live_finish_complete);
        check(l3.accepted && !l3.abort_all && l3.hud_set == HudState::committing && l3.hud_session_active == false &&
                  fsm.state() == SessionState::idle && !fsm.is_recording() && !fsm.is_live(),
              "live_finalizing + live_finish_complete -> idle");
    }

    // 3. Live cancellation from live_active and live_finalizing
    {
        DaemonSessionFSM fsm;
        (void)fsm.transition(SessionEvent::live_start);
        const auto c1 = fsm.transition(SessionEvent::live_cancel);
        check(c1.accepted && c1.abort_all && c1.hud_set == HudState::cancelled && c1.hud_session_active == false &&
                  fsm.state() == SessionState::idle,
              "live_active + live_cancel -> idle with cancelled HUD and session inactive");

        (void)fsm.transition(SessionEvent::live_start);
        (void)fsm.transition(SessionEvent::live_begin_finalize);
        const auto c2 = fsm.transition(SessionEvent::live_cancel);
        check(c2.accepted && c2.abort_all && c2.hud_set == HudState::cancelled && c2.hud_session_active == false &&
                  fsm.state() == SessionState::idle,
              "live_finalizing + live_cancel -> idle with cancelled HUD and session inactive");
        check_rejected(fsm, SessionState::idle, SessionEvent::live_finish_complete,
                       "live_finish_complete rejected after live_finalizing cancel (no Done HUD)");
        const auto restart = fsm.transition(SessionEvent::live_start);
        check(restart.accepted && restart.hud_set == HudState::listening && restart.hud_session_active == true &&
                  fsm.state() == SessionState::live_active,
              "live_start succeeds after live_finalizing cancel");
        (void)fsm.transition(SessionEvent::live_cancel);
    }

    // 4. ABORT from idle is a pure no-op; ABORT from any active state clears HUD session active and hides HUD
    {
        DaemonSessionFSM fsm;
        check(fsm.transitions() == 0 && !fsm.last_event().has_value(), "fresh FSM has 0 transitions and no last_event");
        const auto a_idle = fsm.transition(SessionEvent::abort);
        check(a_idle.accepted && !a_idle.abort_all && !a_idle.hud_set.has_value() &&
                  !a_idle.hud_session_active.has_value() && fsm.state() == SessionState::idle &&
                  fsm.transitions() == 0 && !fsm.last_event().has_value(),
              "idle + abort is a pure no-op with zero HUD/recorder churn and unchanged transition count");

        (void)fsm.transition(SessionEvent::socket_start);
        check(fsm.transitions() == 1 && fsm.last_event() == SessionEvent::socket_start,
              "socket_start increments transitions and records last_event");
        const auto a_sock = fsm.transition(SessionEvent::abort);
        check(a_sock.accepted && a_sock.abort_all && a_sock.hud_set == HudState::hidden &&
                  a_sock.hud_session_active == false && fsm.state() == SessionState::idle &&
                  fsm.transitions() == 2 && fsm.last_event() == SessionEvent::abort,
              "socket_recording + abort -> idle with hud_set=hidden, hud_session_active=false, and updated telemetry");

        (void)fsm.transition(SessionEvent::live_start);
        const auto a_live = fsm.transition(SessionEvent::abort);
        check(a_live.accepted && a_live.abort_all && a_live.hud_set == HudState::hidden &&
                  a_live.hud_session_active == false && fsm.state() == SessionState::idle &&
                  fsm.transitions() == 4 && fsm.last_event() == SessionEvent::abort,
              "live_active + abort -> idle with hud_set=hidden and hud_session_active=false");

        (void)fsm.transition(SessionEvent::live_start);
        (void)fsm.transition(SessionEvent::live_begin_finalize);
        check(fsm.transitions() == 6 && fsm.last_event() == SessionEvent::live_begin_finalize,
              "live_begin_finalize updates transitions and last_event");
        const auto a_fin = fsm.transition(SessionEvent::abort);
        check(a_fin.accepted && a_fin.abort_all && a_fin.hud_set == HudState::hidden &&
                  a_fin.hud_session_active == false && fsm.state() == SessionState::idle &&
                  fsm.transitions() == 7 && fsm.last_event() == SessionEvent::abort,
              "live_finalizing + abort -> idle with hud_set=hidden and hud_session_active=false");

        // P0.1 boundary invariant: recording -> ABORT -> STOP must reject STOP as not recording.
        (void)fsm.transition(SessionEvent::socket_start);
        const auto ab = fsm.transition(SessionEvent::abort);
        check(ab.accepted && ab.abort_all && fsm.state() == SessionState::idle, "socket_recording + abort -> idle");
        const uint64_t t_before_reject = fsm.transitions();
        check_rejected(fsm, SessionState::idle, SessionEvent::socket_stop,
                       "socket_stop after abort is rejected (never OK)");
        check(fsm.transitions() == t_before_reject && fsm.last_event() == SessionEvent::abort,
              "rejected transition leaves transitions() and last_event() unchanged");
    }

    // 5. Invalid events in idle
    {
        DaemonSessionFSM fsm;
        check_rejected(fsm, SessionState::idle, SessionEvent::socket_stop, "idle rejects socket_stop");
        check_rejected(fsm, SessionState::idle, SessionEvent::live_begin_finalize, "idle rejects live_begin_finalize");
        check_rejected(fsm, SessionState::idle, SessionEvent::live_finish_complete,
                       "idle rejects live_finish_complete");
        check_rejected(fsm, SessionState::idle, SessionEvent::live_cancel, "idle rejects live_cancel");
    }

    // 6. Exhaustive BFS state-space verification + 50,000-step adversarial transition fuzzer.
    {
        constexpr std::array<SessionEvent, 6> all_events = {
            SessionEvent::socket_start,         SessionEvent::socket_stop,
            SessionEvent::live_start,           SessionEvent::live_begin_finalize,
            SessionEvent::live_finish_complete, SessionEvent::live_cancel,
        };
        std::set<SessionState> visited;
        std::queue<DaemonSessionFSM> q;
        q.push(DaemonSessionFSM{});
        visited.insert(SessionState::idle);
        while (!q.empty()) {
            const DaemonSessionFSM cur = q.front();
            q.pop();
            for (SessionEvent ev : all_events) {
                DaemonSessionFSM next = cur;
                const SessionEffects fx = next.transition(ev);
                if (!fx.accepted) {
                    check(next.state() == cur.state() && !fx.start_socket && !fx.stop_socket && !fx.start_live &&
                              !fx.stop_live && !fx.abort_all && !fx.hud_session_active.has_value(),
                          "BFS law A: rejected event has zero side effects");
                }
                if (cur.is_live() && next.state() == SessionState::idle) {
                    check(fx.hud_session_active.has_value() && !*fx.hud_session_active,
                          "BFS law B: live -> idle always clears NSActivityLatencyCritical");
                }
                DaemonSessionFSM aborted = next;
                const SessionEffects afx = aborted.transition(SessionEvent::abort);
                if (next.state() == SessionState::idle) {
                    check(afx.accepted && aborted.state() == SessionState::idle && !afx.abort_all &&
                              !afx.hud_set.has_value() && !afx.hud_session_active.has_value() &&
                              aborted.transitions() == next.transitions(),
                          "BFS law C: abort from idle is a pure no-op");
                } else {
                    check(afx.accepted && aborted.state() == SessionState::idle && afx.abort_all &&
                              afx.hud_set == HudState::hidden && afx.hud_session_active == false &&
                              aborted.transitions() == next.transitions() + 1 &&
                              aborted.last_event() == SessionEvent::abort,
                          "BFS law C: abort converges to idle in 1 step from every active state");
                }
                if (visited.insert(next.state()).second)
                    q.push(next);
            }
        }
        check(visited.size() == 4, "BFS visits all 4 canonical SessionState vertices");

        DaemonSessionFSM fuzz;
        bool hw_recording = false;
        bool hw_latency_activity = false;
        uint64_t rng = 0x20261210CAFEBEEFULL;
        for (size_t step = 0; step < 50000; ++step) {
            rng ^= rng >> 12;
            rng ^= rng << 25;
            rng ^= rng >> 27;
            const uint64_t r = (rng * 2685821657736338717ULL) % 7ULL;
            const SessionEvent ev = (r == 6) ? SessionEvent::abort : all_events[size_t(r)];
            const SessionEffects fx = fuzz.transition(ev);
            if (fx.start_socket || fx.start_live)
                hw_recording = true;
            if (fx.stop_socket || fx.abort_all || (fx.accepted && ev == SessionEvent::live_finish_complete))
                hw_recording = false;
            if (fx.hud_session_active.has_value())
                hw_latency_activity = *fx.hud_session_active;
            if (fuzz.state() == SessionState::idle) {
                check(!hw_recording && !hw_latency_activity,
                      "50k fuzz law: idle FSM never leaves recording or latency activity leaked");
            }
        }
    }

    if (failures == 0)
        std::puts("session_fsm_test: all checks passed");
    return failures == 0 ? EXIT_SUCCESS : EXIT_FAILURE;
}
