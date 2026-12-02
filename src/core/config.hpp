#pragma once

#include <iosfwd>
#include <optional>
#include <string>

namespace dictate {
// Optional user configuration read from $ANE_DICTATE_CONFIG, $XDG_CONFIG_HOME/ane-dictate/config, or
// ~/.config/ane-dictate/config. Precedence: CLI flags > environment variables > config file > defaults.
struct Config {
    std::string path;
    bool loaded = false;
    std::optional<std::string> backend, precision, lang, model, socket;
    std::optional<bool> hotkey;
};

// Pure parser for key = value lines (# full-line comments, optional quotes, ~/ expansion on path keys).
// Throws std::runtime_error with origin:line on syntax errors or unknown keys.
Config parse_config(std::istream &in, const std::string &origin, const std::string &home);

// Resolves config path and loads it; returns an empty Config (loaded = false) if the default path does not exist,
// and throws if an explicit ANE_DICTATE_CONFIG path cannot be opened or if the file is malformed.
Config load_config();
} // namespace dictate
