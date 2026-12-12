#pragma once
#include "core/types.hpp"

#include <cstdint>
#include <string>

namespace dictate {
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
};

// Serves the line protocol on a Unix socket until SIGINT or SIGTERM, and with `hotkeys` live dictation typed at the
// cursor while toggled by F18 or Ctrl+Cmd+D; throws if it cannot start.
void serve(const ServeOptions &options);
} // namespace dictate
