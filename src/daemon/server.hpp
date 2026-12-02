#pragma once
#include "core/types.hpp"

#include <string>

namespace dictate {
struct ServeOptions {
    Backend backend;
    Precision precision;
    std::string model, socket;
    Language language;
    bool hotkeys;
};

// Serves the line protocol on a Unix socket until SIGINT or SIGTERM, and with `hotkeys` live dictation typed at the
// cursor while toggled by F18 or Ctrl+Cmd+D; throws if it cannot start.
void serve(const ServeOptions &options);
} // namespace dictate
