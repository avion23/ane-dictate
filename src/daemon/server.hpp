#pragma once
#include "core/types.hpp"

#include <cstdint>
#include <functional>
#include <string>

namespace dictate {
class Transcriber;

struct ServeOptions {
    Backend backend;
    Precision precision;
    std::string model, socket;
    Language language;
    bool hotkeys;
    uint32_t max_minutes = 0; // live dictation stops itself after this long; 0: never
    std::string vocab = {};
    LanguageMask active_languages = LanguageMask::all_supported();
    bool voice_commands = false;
    uint32_t idle_trim_ms = 30000; // quiet idle window before releasing reusable ASR scratch; 0: disabled
    bool no_hud = false;           // headless serve mode: never construct/wire the AppKit HUD
};

// Serves the line protocol on a Unix socket until SIGINT or SIGTERM, and with `hotkeys` live dictation typed at the
// cursor while toggled by F18 or Ctrl+Cmd+D; throws if it cannot start.
void serve(const ServeOptions &options);

// Serves the Unix-socket daemon loop using a caller-owned Transcriber (without hotkeys/HUD) until EVFILT_USER
// `shutdown_ident` is triggered on `kq_fd`; invokes `on_ready(kq_fd, shutdown_ident)` once listening.
void serve_with_transcriber(Transcriber &transcriber, const ServeOptions &options,
                            std::function<void(int kq_fd, uintptr_t shutdown_ident)> on_ready = {});
} // namespace dictate
