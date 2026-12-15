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
// Extracts the value slice of the trimmed text after '=' without allocating. Returns {value, nullptr} on success
// or {{}, error_reason} when a quoted string is unterminated or followed by non-comment tokens.
constexpr std::pair<std::string_view, const char *> unquote_config_value(std::string_view s) noexcept {
    if (s.empty() || (s.front() != '"' && s.front() != '\''))
        return {trim(s.substr(0, s.find('#'))), nullptr};
    const size_t close = s.find(s.front(), 1);
    if (close == std::string_view::npos)
        return {{}, "unterminated quote"};
    const std::string_view rest = trim(s.substr(close + 1));
    if (!rest.empty() && rest.front() != '#')
        return {{}, "unexpected text after the closing quote"};
    return {s.substr(1, close - 1), nullptr};
}

constexpr std::optional<bool> parse_bool_token(std::string_view val) noexcept {
    if (val == "true" || val == "1" || val == "yes")
        return true;
    if (val == "false" || val == "0" || val == "no")
        return false;
    return std::nullopt;
}

constexpr bool is_all_digits(std::string_view s) noexcept {
    if (s.empty())
        return false;
    for (const char ch : s) {
        if (ch < '0' || ch > '9')
            return false;
    }
    return true;
}

static_assert(unquote_config_value("q8 # inline comment").first == "q8" &&
              unquote_config_value("'a # b' # ok").first == "a # b" &&
              unquote_config_value("'unterminated").second != nullptr &&
              unquote_config_value("\"ok\" trailing").second != nullptr);
static_assert(parse_bool_token("yes") == true && parse_bool_token("0") == false && !parse_bool_token("maybe"));
static_assert(is_all_digits("120") && !is_all_digits("-0") && !is_all_digits(""));

std::string parse_value(std::string_view s) {
    const auto [slice, err] = unquote_config_value(s);
    if (err)
        throw std::runtime_error(err);
    return std::string(slice);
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

bool parse_bool_option(std::string_view val, const std::string &origin, size_t line, std::string_view key) {
    if (const auto parsed = parse_bool_token(val))
        return *parsed;
    throw bad_line(origin, line, std::string(key) + " expects true or false");
}

std::string xdg_config_dir(const std::string &home) {
    const std::string xdg = env_str("XDG_CONFIG_HOME");
    if (!xdg.empty())
        return xdg + "/ane-dictate";
    if (!home.empty())
        return home + "/.config/ane-dictate";
    return {};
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
        constexpr std::pair<std::string_view, std::optional<std::string> Config::*> kStringFields[] = {
            {"backend", &Config::backend}, {"precision", &Config::precision}, {"lang", &Config::lang},
            {"model", &Config::model},     {"socket", &Config::socket},       {"vocab", &Config::vocab},
        };
        constexpr std::pair<std::string_view, std::optional<bool> Config::*> kBoolFields[] = {
            {"hotkey", &Config::hotkey},
            {"voice_commands", &Config::voice_commands},
        };
        bool matched = false;
        for (const auto &[name, member] : kStringFields) {
            if (key == name) {
                c.*member = std::move(val);
                matched = true;
                break;
            }
        }
        if (matched)
            continue;
        for (const auto &[name, member] : kBoolFields) {
            if (key == name) {
                c.*member = parse_bool_option(val, origin, line, name);
                matched = true;
                break;
            }
        }
        if (matched)
            continue;
        if (key == "max_minutes") {
            // Digits only: from_chars alone would take "-0", and a sign or a fraction is a mistake worth reporting.
            uint32_t minutes = 0;
            const auto [end, ec] = std::from_chars(val.data(), val.data() + val.size(), minutes);
            if (!is_all_digits(val) || ec != std::errc() || end != val.data() + val.size())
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
        if (const std::string dir = xdg_config_dir(home); !dir.empty())
            path = dir + "/config";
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
    const std::string dir = xdg_config_dir(env_str("HOME"));
    if (dir.empty())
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
