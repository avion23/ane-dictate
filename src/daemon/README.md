# Background Daemon, Session FSM & Unix Socket IPC (`src/daemon/`)

## What
The long-lived `ane-dictate serve` event loop ([`server.cpp`](server.cpp)), explicit single-owner session state machine ([`session_fsm.hpp`](session_fsm.hpp)), priority-coalescing hotkey/sleep mailbox ([`hotkey_mailbox.hpp`](hotkey_mailbox.hpp)), hexagonal hardware/test adapter ports ([`ports.hpp`](ports.hpp)), and local Unix domain socket server/client ([`ipc.hpp`](ipc.hpp), [`ipc.cpp`](ipc.cpp)) driving `src/platform/` and `src/asr/`.

## Why
Loading a warm CoreML ANE encoder takes ~89–194 ms (`cohere-coreml`). Keeping one single-owner daemon warm lets F18 / `Ctrl+Cmd+D` hotkeys and CLI commands (`START`, `STOP`, `ABORT`, `STATUS`, `RELOAD_VOCAB`, `TRANSCRIBE`) execute immediately with deterministic audio/HUD cleanup.

## How
- **Explicit `DaemonSessionFSM` ([`session_fsm.hpp`](session_fsm.hpp)):**
  - Unifies `idle`, `socket_recording`, `live_active`, and `live_finalizing` under exhaustive `switch` transitions returning stack-only POD `SessionEffects` (`<= 64 B`).
  - Owned exclusively on `EngineActor`'s thread (updating atomic `state_mirror_` on every transition for lock-free `STATUS` and hotkey cancel checks) and guarantees `ABORT` always emits both `hud->set_session_active(false)` and `hud->set(HudState::hidden)`.
- **Lock-free single-owner actor & small non-blocking queues ([`server.cpp`](server.cpp), [`../core/spsc_queue.hpp`](../core/spsc_queue.hpp), [`../platform/wake_signal.hpp`](../platform/wake_signal.hpp)):**
  - Zero mutexes and zero condition variables across the daemon and platform audio/hotkey subsystems.
  - Hotkeys and `NSWorkspaceWillSleepNotification` post to an atomic priority-coalescing `HotkeyMailbox` (`none < toggle < cancel < system_sleep < quit`), `ClientReactor` answers `STATUS`/`TRACE`/`ABORT` immediately without waiting on inference and submits async socket commands into a fixed 4-slot owned `SocketCall` pool (`SpscRing<uint8_t, 4>` submit/complete rings, fail-fast `"ERR busy"` when full, completed via one persistent `EVFILT_USER` on the reactor `kqueue`), CoreAudio RT callbacks write into a wait-free `SpscSampleRing`, text injection uses verified atomic `AXUIElement` `kAXSelectedTextAttribute` edits with `CGEvent` fallback, and `ane-dictate doctor` verifies the live peer via `LOCAL_PEERPID` + `SecStaticCode`.
- **`kqueue` reactor + single-line IPC ([`ipc.cpp`](ipc.cpp), [`server.cpp`](server.cpp)):**
  - Binds `$DARWIN_USER_TEMP_DIR/ane-dictate.sock` with exclusive `O_EXLOCK | O_NONBLOCK | O_NOFOLLOW` lock (`<sock>.lock`), `umask(0177)` (`0600` file mode), `SO_NOSIGPIPE`, and `getpeereid` same-UID verification.
  - Multiplexes `SIGINT`/`SIGTERM` and listener `EVFILT_READ` via `kqueue`; bounded `max_request = 4096 B`, `max_reply = 1 MiB`, `io_timeout = 2 s`, `reply_timeout = 300 s`.
- **Why Unix Domain Sockets (`AF_UNIX`, `SOCK_STREAM`) — NOT UDP:**
  - Filesystem `0600` ACLs + `getpeereid` kernel UID checks enforce local user isolation (unencrypted UDP on localhost has no UID peer check).
  - Supports multi-kilobyte transcripts up to `1 MiB` (`max_reply`) without 65 KB datagram caps, packet reordering, or loss.
  - Kernel `EOF` / `ECONNRESET` detects crashed clients/daemons immediately without heartbeat polling.

## Constraints & Invariants
- **Unbounded `START`/`STOP` duration:** Removed the 5-minute `max_record_samples` cap; socket recordings use `SampleWindow::Mode::unbounded`, while live dictation bounds unread memory via `sliding_window` (`60 s`).
- **RAII resource lifetimes:** File descriptors (`ipc::Fd`, `WakeSignal`), `Listener` socket/lock cleanup, and hotkey/recorder scopes tie cleanup directly to destructors.
- **No silent hotkey/recorder races:** All `SessionState` transitions execute on the single `EngineActor` thread through `Engine::transition` with zero locks.
