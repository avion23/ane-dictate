#include "core/config.hpp"

#include "core/types.hpp"

#include <charconv>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <istream>
#include <stdexcept>
#include <string_view>

namespace dictate {
namespace {
// The value of the trimmed text after '='. A value that starts with a quote runs to the next same quote, verbatim, and
// only a comment may follow it; any other value runs to the first '#' and its quote characters are literal. Throws
// the reason a value is malformed.
std::string parse_value(std::string_view s) {
    if (s.empty() || (s.front() != '"' && s.front() != '\''))
        return std::string(trim(s.substr(0, s.find('#'))));
    const size_t close = s.find(s.front(), 1);
    if (close == std::string_view::npos)
        throw std::runtime_error("unterminated quote");
    const std::string_view rest = trim(s.substr(close + 1));
    if (!rest.empty() && rest.front() != '#')
        throw std::runtime_error("unexpected text after the closing quote");
    return std::string(s.substr(1, close - 1));
}

std::string expand_home(std::string value, const std::string &home) {
    if (value != "~" && value.rfind("~/", 0) != 0)
        return value;
    if (home.empty())
        throw std::runtime_error("cannot expand '~' without HOME");
    return home + value.substr(1);
}

std::string env_str(const char *name) {
    const char *v = std::getenv(name);
    return v && *v ? std::string(v) : std::string();
}

std::runtime_error bad_line(const std::string &origin, size_t line, const std::string &msg) {
    return std::runtime_error(origin + ":" + std::to_string(line) + ": " + msg);
}
} // namespace

Config parse_config(std::istream &in, const std::string &origin, const std::string &home) {
    Config c{};
    c.path = origin;
    c.loaded = true;
    std::string raw;
    size_t line = 0;
    while (std::getline(in, raw)) {
        ++line;
        const std::string_view stripped = trim(raw);
        if (stripped.empty() || stripped.front() == '#')
            continue;
        const size_t eq = stripped.find('=');
        if (eq == std::string_view::npos)
            throw bad_line(origin, line, "expected 'key = value'");
        const std::string_view key = trim(stripped.substr(0, eq));
        std::string val;
        try {
            val = parse_value(trim(stripped.substr(eq + 1)));
            if (key == "model" || key == "socket" || key == "vocab")
                val = expand_home(std::move(val), home);
        } catch (const std::runtime_error &e) {
            throw bad_line(origin, line, e.what());
        }
        if (key.empty() || val.empty())
            throw bad_line(origin, line, "empty key or value");
        if (key == "backend")
            c.backend = val;
        else if (key == "precision")
            c.precision = val;
        else if (key == "lang")
            c.lang = val;
        else if (key == "model")
            c.model = val;
        else if (key == "socket")
            c.socket = val;
        else if (key == "vocab")
            c.vocab = val;
        else if (key == "hotkey") {
            if (val == "true" || val == "1" || val == "yes")
                c.hotkey = true;
            else if (val == "false" || val == "0" || val == "no")
                c.hotkey = false;
            else
                throw bad_line(origin, line, "hotkey expects true or false");
        } else if (key == "voice_commands") {
            if (val == "true" || val == "1" || val == "yes")
                c.voice_commands = true;
            else if (val == "false" || val == "0" || val == "no")
                c.voice_commands = false;
            else
                throw bad_line(origin, line, "voice_commands expects true or false");
        } else if (key == "max_minutes") {
            // Digits only: from_chars alone would take "-0", and a sign or a fraction is a mistake worth reporting.
            uint32_t minutes = 0;
            const auto [end, ec] = std::from_chars(val.data(), val.data() + val.size(), minutes);
            if (val.find_first_not_of("0123456789") != std::string::npos || ec != std::errc() ||
                end != val.data() + val.size())
                throw bad_line(origin, line, "max_minutes expects a whole number of minutes (0 = unlimited)");
            c.max_minutes = minutes;
        } else {
            throw bad_line(origin, line, "unknown key '" + std::string(key) + "'");
        }
    }
    return c;
}

Config load_config() {
    const std::string home = env_str("HOME");
    const std::string explicit_path = env_str("ANE_DICTATE_CONFIG");
    std::string path = explicit_path;
    if (path.empty()) {
        const std::string xdg = env_str("XDG_CONFIG_HOME");
        if (!xdg.empty())
            path = xdg + "/ane-dictate/config";
        else if (!home.empty())
            path = home + "/.config/ane-dictate/config";
    }
    if (path.empty())
        return {};
    std::error_code ec;
    if (explicit_path.empty() && !std::filesystem::exists(path, ec)) {
        Config c{};
        c.path = path;
        return c;
    }
    // A directory opens for reading and then yields no lines, which would pass for an empty config.
    std::ifstream file(path);
    if (!file || !std::filesystem::is_regular_file(path, ec))
        throw std::runtime_error(path + ": cannot open config file");
    return parse_config(file, path, home);
}

std::string default_vocab_path() {
    const std::string xdg = env_str("XDG_CONFIG_HOME");
    const std::string home = env_str("HOME");
    std::string dir;
    if (!xdg.empty())
        dir = xdg + "/ane-dictate";
    else if (!home.empty())
        dir = home + "/.config/ane-dictate";
    else
        return {};
    std::error_code ec;
    for (const char *name : {"/vocab.json", "/vocab.txt"}) {
        const std::string candidate = dir + name;
        if (std::filesystem::is_regular_file(candidate, ec))
            return candidate;
    }
    return {};
}
} // namespace dictate
