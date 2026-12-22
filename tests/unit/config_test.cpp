#include "core/config.hpp"
#include "core/types.hpp"

#include <cstdio>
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

void check_throws(const std::string &text, const char *needle, const std::string &home = "/Users/alice") {
    std::istringstream in(text);
    try {
        (void)dictate::parse_config(in, "test.conf", home);
    } catch (const std::runtime_error &e) {
        if (std::string(e.what()).find(needle) == std::string::npos)
            throw std::runtime_error(std::string("unexpected error: ") + e.what());
        return;
    }
    throw std::runtime_error(std::string("expected error containing: ") + needle);
}
} // namespace

int main() try {
    {
        std::istringstream in(
            "# comment line\n"
            "\n"
            "  backend = cohere-coreml   # inline comment\n"
            "precision = \"q4\" # quoted + inline comment\n"
            "lang = 'de'\n"
            "model = \"~/Library/Application Support/ane-dictate/model#1\"\n"
            "socket = ~/run/dictate.sock\n"
            "vocab = ~/vocab.json\n"
            "hotkey = false\n"
            "voice_commands = true\r\n");
        const auto c = dictate::parse_config(in, "cfg", "/Users/alice");
        check(c.loaded && c.path == "cfg", "loaded metadata");
        check(c.backend && *c.backend == "cohere-coreml", "backend");
        check(c.precision && *c.precision == "q4", "precision quoted");
        check(c.lang && *c.lang == "de", "lang single-quoted");
        check(c.model && *c.model == "/Users/alice/Library/Application Support/ane-dictate/model#1", "model ~ expand");
        check(c.socket && *c.socket == "/Users/alice/run/dictate.sock", "socket ~ expand");
        check(c.vocab && *c.vocab == "/Users/alice/vocab.json", "vocab ~ expand");
        check(c.hotkey && !*c.hotkey, "hotkey false");
        check(c.voice_commands && *c.voice_commands, "voice_commands true");
    }
    check_throws("badline\n", "test.conf:1: expected 'key = value'");
    check_throws("backend = \n", "test.conf:1: empty key or value");
    check_throws("\nunknown = 1\n", "test.conf:2: unknown key 'unknown'");
    check_throws("hotkey = maybe\n", "test.conf:1: hotkey expects true or false");
    check_throws("voice_commands = maybe\n", "test.conf:1: voice_commands expects true or false");

    // A quoted value ends at its closing quote; only a comment may follow. Quote characters inside a bare value
    // are literal and do not hide a comment.
    check_throws("model = \"/a/b\n", "test.conf:1: unterminated quote");
    check_throws("model = '/a/b\"\n", "test.conf:1: unterminated quote");
    check_throws("model = \"/a\" /b\n", "test.conf:1: unexpected text after the closing quote");
    check_throws("model = \"\"\n", "test.conf:1: empty key or value");
    check_throws("model = # nothing\n", "test.conf:1: empty key or value");
    check_throws(" = q4\n", "test.conf:1: empty key or value");
    // Without a home directory "~/" cannot be expanded and must not become a directory literally named "~".
    check_throws("socket = ~/run/dictate.sock\n", "test.conf:1: cannot expand '~' without HOME", "");
    check_throws("vocab = ~/vocab.txt\n", "test.conf:1: cannot expand '~' without HOME", "");
    check_throws("model = ~\n", "test.conf:1: cannot expand '~' without HOME", "");
    {
        std::istringstream in("model = /Users/bob's models/it's # trailing comment\n"
                              "socket = \" spaced # not a comment \"   # comment\n"
                              "lang = \"it's\"\n"
                              "backend = ~cohere\n"
                              "hotkey = yes");
        const auto c = dictate::parse_config(in, "cfg", "");
        check(c.model && *c.model == "/Users/bob's models/it's", "apostrophes in a bare value are literal");
        check(c.socket && *c.socket == " spaced # not a comment ", "quoted value keeps spaces and '#'");
        check(c.lang && *c.lang == "it's", "other quote character inside a quoted value");
        check(c.backend && *c.backend == "~cohere", "only ~ and ~/ are home-relative");
        check(c.hotkey && *c.hotkey, "last line without a newline");
    }

    // Explicit ANE_DICTATE_CONFIG pointing to a real file vs missing file.
    const auto tmp = std::filesystem::temp_directory_path() / "ane-dictate-config-test.conf";
    {
        std::ofstream out(tmp);
        out << "backend = cohere\nprecision = q4\nhotkey = true\n";
    }
    setenv("ANE_DICTATE_CONFIG", tmp.c_str(), 1);
    const auto loaded = dictate::load_config();
    check(loaded.loaded && loaded.backend == "cohere" && loaded.precision == "q4" && loaded.hotkey == true,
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

    // A directory opens for reading but yields no lines; it must not pass for an empty, loaded config.
    const auto dir = std::filesystem::temp_directory_path() / "ane-dictate-config-test.d";
    std::filesystem::create_directory(dir);
    setenv("ANE_DICTATE_CONFIG", dir.c_str(), 1);
    threw = false;
    try {
        (void)dictate::load_config();
    } catch (const std::runtime_error &) {
        threw = true;
    }
    std::filesystem::remove(dir);
    check(threw, "ANE_DICTATE_CONFIG naming a directory throws");
    unsetenv("ANE_DICTATE_CONFIG");

    // max_minutes: a whole number of minutes, 0 meaning unlimited; unset when absent.
    {
        std::istringstream none("backend = cohere-coreml\n");
        const auto none_cfg = dictate::parse_config(none, "t", "");
        check(!none_cfg.max_minutes.has_value(), "max_minutes unset by default");
        check(!none_cfg.voice_commands.has_value(), "voice_commands unset by default");
        std::istringstream vc_false("voice_commands = 0\n");
        check(dictate::parse_config(vc_false, "t", "").voice_commands == false, "voice_commands 0");
        std::istringstream zero("max_minutes = 0\n");
        check(dictate::parse_config(zero, "t", "").max_minutes == 0u, "max_minutes 0");
        std::istringstream ninety("max_minutes = \"90\"  # quoted\n");
        check(dictate::parse_config(ninety, "t", "").max_minutes == 90u, "max_minutes 90");
        std::istringstream largest("max_minutes = 4294967295\n");
        check(dictate::parse_config(largest, "t", "").max_minutes == 4294967295u, "max_minutes UINT32_MAX");
    }
    for (const char *bad : {"-1", "-0", "+5", "1.5", "5m", "0x10", "1e3", " ", "4294967296", "99999999999999999999"})
        check_throws(std::string("max_minutes = '") + bad + "'\n", "max_minutes expects a whole number");

    // default_vocab_path auto-discovers vocab.json then vocab.txt under XDG_CONFIG_HOME or HOME/.config.
    {
        const auto xdg_root = std::filesystem::temp_directory_path() / "ane-dictate-xdg-vocab-test";
        std::filesystem::remove_all(xdg_root);
        const auto app_dir = xdg_root / "ane-dictate";
        std::filesystem::create_directories(app_dir);

        const char *prev_xdg = std::getenv("XDG_CONFIG_HOME");
        const std::string saved_xdg = prev_xdg ? prev_xdg : "";
        setenv("XDG_CONFIG_HOME", xdg_root.c_str(), 1);
        check(dictate::default_vocab_path().empty(), "empty when no vocab file exists");

        {
            std::ofstream out(app_dir / "vocab.txt");
            out << "Kubernetes\n";
        }
        check(dictate::default_vocab_path() == (app_dir / "vocab.txt").string(), "discovers vocab.txt");

        {
            std::ofstream out(app_dir / "vocab.json");
            out << "{}\n";
        }
        check(dictate::default_vocab_path() == (app_dir / "vocab.json").string(), "prefers vocab.json over vocab.txt");

        if (prev_xdg)
            setenv("XDG_CONFIG_HOME", saved_xdg.c_str(), 1);
        else
            unsetenv("XDG_CONFIG_HOME");
        std::filesystem::remove_all(xdg_root);
    }

    // Backend, precision, and language enum parsers.
    check(dictate::parse_backend("cohere-coreml") == dictate::Backend::cohere_coreml, "parse cohere-coreml");
    check(dictate::parse_backend("cohere") == dictate::Backend::cohere_coreml, "parse cohere alias");
    for (const char *legacy : {"parakeet-ane", "parakeet", "parakeet-coreml", "parakeet-mlx", "whistle", "unknown"})
        check(!dictate::parse_backend(legacy).has_value(), "reject removed/unknown backend");
    check(!dictate::parse_precision("q8").has_value(), "reject retired q8 bundle precision");
    check(!dictate::parse_precision("fp16").has_value(), "fp16 is not a precision to choose");
    check(dictate::parse_precision("q4") == dictate::Precision::q4, "parse q4");
    check(!dictate::parse_precision("int8").has_value(), "reject unknown precision");
    check(dictate::parse_language("auto") == dictate::Language::detect, "parse auto");
    check(dictate::parse_language("de") == dictate::Language::de, "parse de");
    for (const char *code : {"ar", "de", "el", "en", "es", "fr", "it", "ja", "ko", "nl", "pl", "pt", "vi", "zh"}) {
        const auto parsed = dictate::parse_language(code);
        check(parsed.has_value() && *parsed != dictate::Language::detect, "parse supported Cohere language");
        const auto mask = dictate::LanguageMask::parse(code);
        check(mask.has_value() && mask->single_language() == parsed, "LanguageMask round-trips Cohere language");
    }
    for (const char *removed :
         {"ru", "uk", "bg", "cs", "sk", "hu", "ro", "hr", "sl", "da", "sv", "fi", "et", "lv", "lt", "mt", "xx"}) {
        check(!dictate::parse_language(removed).has_value(), "reject non-Cohere/unknown lang");
        check(!dictate::LanguageMask::parse(removed).has_value(), "LanguageMask rejects non-Cohere/unknown lang");
    }
    // Order-preserving primary language prior in LanguageMask.
    {
        const auto m_es = dictate::LanguageMask::parse("es,de,en");
        const auto m_de = dictate::LanguageMask::parse("de,en,es");
        const auto m_auto = dictate::LanguageMask::parse("auto");
        check(m_es.has_value() && m_es->primary == dictate::Language::es, "parse es,de,en records primary=es");
        check(m_de.has_value() && m_de->primary == dictate::Language::de, "parse de,en,es records primary=de");
        check(m_es->bits == m_de->bits && *m_es != *m_de, "de,en,es != es,de,en despite identical bitset");
        check(m_auto.has_value() && m_auto->is_unconstrained() && m_auto->primary == dictate::Language::detect,
              "auto mask is unconstrained");
        const auto m_lenient = dictate::LanguageMask::parse_lenient("xx,es-419,de");
        check(m_lenient.has_value() && m_lenient->primary == dictate::Language::es &&
                  m_lenient->contains(dictate::Language::de),
              "parse_lenient records first valid non-detect primary");
    }
    return 0;
} catch (const std::exception &e) {
    std::fprintf(stderr, "config-test: %s\n", e.what());
    return 1;
}
