#pragma once
#include "transcriber.hpp"

#include <optional>
#include <string>
#include <string_view>

namespace dictate {
// "auto" selects detection; otherwise one of language_codes.
std::optional<Language> parse_language(std::string_view code);
// $DARWIN_USER_TEMP_DIR/ane-dictate.sock
std::string default_socket();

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

// Sends one request line and returns the reply line without its newline, or nothing if no daemon listens.
std::optional<std::string> request(const std::string &socket, const std::string &line);
} // namespace dictate
