#include "core/config.hpp"

#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <istream>
#include <stdexcept>
#include <string_view>

namespace dictate {
namespace {
std::string_view trim(std::string_view s) {
    while (!s.empty() && (s.front() == ' ' || s.front() == '\t' || s.front() == '\r'))
        s.remove_prefix(1);
    while (!s.empty() && (s.back() == ' ' || s.back() == '\t' || s.back() == '\r'))
        s.remove_suffix(1);
    return s;
}

std::string unquote(std::string_view s) {
    if (s.size() >= 2 && ((s.front() == '"' && s.back() == '"') || (s.front() == '\'' && s.back() == '\'')))
        return std::string(s.substr(1, s.size() - 2));
    return std::string(s);
}

std::string_view strip_comment(std::string_view s) {
    char quote = 0;
    for (size_t i = 0; i < s.size(); ++i) {
        if (quote) {
            if (s[i] == quote)
                quote = 0;
        } else if (s[i] == '"' || s[i] == '\'') {
            quote = s[i];
        } else if (s[i] == '#') {
            return trim(s.substr(0, i));
        }
    }
    return trim(s);
}

std::string expand_home(std::string value, const std::string &home) {
    if (!home.empty() && (value == "~" || value.rfind("~/", 0) == 0))
        return home + value.substr(1);
    return value;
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
        const std::string val = unquote(strip_comment(trim(stripped.substr(eq + 1))));
        if (key.empty() || val.empty())
            throw bad_line(origin, line, "empty key or value");
        if (key == "backend")
            c.backend = val;
        else if (key == "precision")
            c.precision = val;
        else if (key == "lang")
            c.lang = val;
        else if (key == "model")
            c.model = expand_home(val, home);
        else if (key == "socket")
            c.socket = expand_home(val, home);
        else if (key == "hotkey") {
            if (val == "true" || val == "1" || val == "yes")
                c.hotkey = true;
            else if (val == "false" || val == "0" || val == "no")
                c.hotkey = false;
            else
                throw bad_line(origin, line, "hotkey expects true or false");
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
    std::ifstream file(path);
    if (!file)
        throw std::runtime_error(path + ": cannot open config file");
    return parse_config(file, path, home);
}
} // namespace dictate
