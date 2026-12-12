#pragma once

#include <cstdint>
#include <iosfwd>
#include <optional>
#include <string>

namespace dictate {
// Optional user configuration read from $ANE_DICTATE_CONFIG, $XDG_CONFIG_HOME/ane-dictate/config, or
// ~/.config/ane-dictate/config. Precedence: CLI flags > environment variables > config file > defaults.
struct Config {
    std::string path;
    bool loaded = false;
    std::optional<std::string> backend, precision, lang, model, socket, vocab;
    std::optional<bool> hotkey;
    std::optional<bool> voice_commands;
    std::optional<uint32_t> max_minutes; // live dictation stops itself after this long; 0 or unset: never
};

// Pure parser for key = value lines. '#' starts a comment, except inside a value that begins with ' or ": such a value
// runs verbatim to the matching quote. On the path keys (model, socket, vocab) a leading ~ or ~/ becomes `home`.
// Throws std::runtime_error with origin:line on syntax errors, unknown keys, or a ~ path while `home` is empty.
Config parse_config(std::istream &in, const std::string &origin, const std::string &home);

// Resolves config path and loads it; returns an empty Config (loaded = false) if the default path does not exist,
// and throws if an explicit ANE_DICTATE_CONFIG path cannot be opened or if the file is malformed.
Config load_config();

// Auto-discovers $XDG_CONFIG_HOME/ane-dictate/vocab.{json,txt} or ~/.config/ane-dictate/vocab.{json,txt}, returning
// the first existing regular file, or an empty string if none exists.
std::string default_vocab_path();
} // namespace dictate
