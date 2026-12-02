#include "core/config.hpp"

#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <stdexcept>
#include <string>

namespace {
void check(bool ok, const char *what) {
    if (!ok)
        throw std::runtime_error(std::string("failed: ") + what);
}

void check_throws(const std::string &text, const char *needle) {
    std::istringstream in(text);
    try {
        (void)dictate::parse_config(in, "test.conf", "/Users/alice");
    } catch (const std::runtime_error &e) {
        if (std::string(e.what()).find(needle) == std::string::npos)
            throw std::runtime_error(std::string("unexpected error: ") + e.what());
        return;
    }
    throw std::runtime_error(std::string("expected error containing: ") + needle);
}
} // namespace

int main() {
    {
        std::istringstream in(
            "# comment line\n"
            "\n"
            "  backend = whistle   # inline comment\n"
            "precision = \"q4\" # quoted + inline comment\n"
            "lang = 'de'\n"
            "model = \"~/Library/Application Support/ane-dictate/model#1\"\n"
            "socket = ~/run/dictate.sock\n"
            "hotkey = false\r\n");
        const auto c = dictate::parse_config(in, "cfg", "/Users/alice");
        check(c.loaded && c.path == "cfg", "loaded metadata");
        check(c.backend && *c.backend == "whistle", "backend");
        check(c.precision && *c.precision == "q4", "precision quoted");
        check(c.lang && *c.lang == "de", "lang single-quoted");
        check(c.model && *c.model == "/Users/alice/Library/Application Support/ane-dictate/model#1", "model ~ expand");
        check(c.socket && *c.socket == "/Users/alice/run/dictate.sock", "socket ~ expand");
        check(c.hotkey && !*c.hotkey, "hotkey false");
    }
    check_throws("badline\n", "test.conf:1: expected 'key = value'");
    check_throws("backend = \n", "test.conf:1: empty key or value");
    check_throws("\nunknown = 1\n", "test.conf:2: unknown key 'unknown'");
    check_throws("hotkey = maybe\n", "test.conf:1: hotkey expects true or false");

    // Explicit ANE_DICTATE_CONFIG pointing to a real file vs missing file.
    const auto tmp = std::filesystem::temp_directory_path() / "ane-dictate-config-test.conf";
    {
        std::ofstream out(tmp);
        out << "backend = parakeet\nprecision = fp16\nhotkey = true\n";
    }
    setenv("ANE_DICTATE_CONFIG", tmp.c_str(), 1);
    const auto loaded = dictate::load_config();
    check(loaded.loaded && loaded.backend == "parakeet" && loaded.precision == "fp16" && loaded.hotkey == true,
          "load_config explicit file");
    std::filesystem::remove(tmp);

    setenv("ANE_DICTATE_CONFIG", tmp.c_str(), 1);
    bool threw = false;
    try {
        (void)dictate::load_config();
    } catch (const std::runtime_error &) {
        threw = true;
    }
    check(threw, "missing explicit ANE_DICTATE_CONFIG throws");
    unsetenv("ANE_DICTATE_CONFIG");
    return 0;
}
