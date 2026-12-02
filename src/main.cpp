#include "audio.hpp"
#include "server.hpp"

#include <cerrno>
#include <climits>
#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <optional>
#include <stdexcept>
#include <string>

namespace {
constexpr char usage[] =
    "usage: ane-dictate serve [--backend B] [--precision P] [--model DIR] [--socket PATH] [--lang LANG] [--no-hotkey]\n"
    "       ane-dictate start|abort|status [--socket PATH]\n"
    "       ane-dictate stop [--socket PATH] [--lang LANG]\n"
    "       ane-dictate transcribe [--backend B] [--precision P] [--model DIR] [--socket PATH] [--lang LANG] CLIP.wav\n"
    "  Local dictation. 'serve' keeps the speech model warm and records the microphone\n"
    "  between 'start' and 'stop', which prints the text. Unless --no-hotkey, F18 or Ctrl+Cmd+D toggles live\n"
    "  dictation typed at the cursor (needs Accessibility permission) and Escape cancels it. 'transcribe' uses the\n"
    "  daemon if it runs, else loads the model itself; clips are mono 16 kHz PCM16 or float32 WAV.\n"
    "  B: whistle (Whistle on the Neural Engine, default) or parakeet (Parakeet TDT 0.6B v3 on the GPU via MLX);\n"
    "  defaults to $ANE_DICTATE_BACKEND. P: fp16 (default), q8 or q4 weights, parakeet only; defaults to\n"
    "  $ANE_DICTATE_PRECISION.\n"
    "  LANG: auto (default), en, de, fr, es, it, nl, pl. Parakeet detects 25 European languages itself and\n"
    "  ignores a fixed LANG.\n"
    "  --model defaults to $ANE_DICTATE_MODEL or ~/Library/Application Support/ane-dictate/model (whistle) or\n"
    "  .../ane-dictate/parakeet (parakeet).\n"
    "  --socket defaults to $ANE_DICTATE_SOCKET or $TMPDIR/ane-dictate.sock.\n";

// A command-line mistake (exit 2, with usage on stderr) or --help (exit 0, usage on stdout).
struct Usage : std::runtime_error {
    bool help;
    explicit Usage(const std::string &message, bool help = false) : std::runtime_error(message), help(help) {}
};

enum class Command { serve, start, stop, abort, status, transcribe };
enum Option : unsigned { model = 1, socket = 2, lang = 4, no_hotkey = 8, backend = 16, precision = 32 };

struct Args {
    Command command;
    std::string model, socket, lang, clip, backend_name, precision_name;
    bool hotkeys = true;
    dictate::Backend backend = dictate::Backend::whistle;
    dictate::Precision precision = dictate::Precision::fp16;
};

struct Spec {
    const char *name;
    Command command;
    unsigned options;
};
constexpr Spec specs[] = {
    {"serve", Command::serve, model | socket | lang | no_hotkey | backend | precision},
    {"start", Command::start, socket},
    {"stop", Command::stop, socket | lang},
    {"abort", Command::abort, socket},
    {"status", Command::status, socket},
    {"transcribe", Command::transcribe, model | socket | lang | backend | precision},
};

std::string env_or(const char *name, std::string fallback) {
    const char *value = std::getenv(name);
    return value && *value ? value : std::move(fallback);
}

std::optional<dictate::Backend> parse_backend(const std::string &name) {
    if (name == "whistle")
        return dictate::Backend::whistle;
    if (name == "parakeet")
        return dictate::Backend::parakeet;
    return std::nullopt;
}

std::optional<dictate::Precision> parse_precision(const std::string &name) {
    if (name == "fp16")
        return dictate::Precision::fp16;
    if (name == "q8")
        return dictate::Precision::q8;
    if (name == "q4")
        return dictate::Precision::q4;
    return std::nullopt;
}

const char *model_subdir(dictate::Backend backend) {
    switch (backend) {
    case dictate::Backend::whistle:
        return "model";
    case dictate::Backend::parakeet:
        return "parakeet";
    }
    throw std::logic_error("unknown backend");
}

Args parse(int argc, char **argv) {
    if (argc < 2)
        throw Usage(usage);
    const Spec *spec = nullptr;
    for (const auto &s : specs)
        if (!std::strcmp(argv[1], s.name))
            spec = &s;
    if (!spec && (!std::strcmp(argv[1], "--help") || !std::strcmp(argv[1], "-h")))
        throw Usage(usage, true);
    if (!spec)
        throw Usage("unknown command '" + std::string(argv[1]) + "'\n" + usage);
    Args a{};
    a.command = spec->command;
    for (int i = 2; i < argc; ++i) {
        const std::string arg = argv[i];
        auto allow = [&](Option option) {
            if (!(spec->options & option))
                throw Usage(arg + " does not apply to '" + spec->name + "'");
        };
        auto value = [&](Option option) {
            allow(option);
            if (i + 1 >= argc)
                throw Usage(arg + " needs a value");
            return std::string(argv[++i]);
        };
        if (arg == "--model")
            a.model = value(model);
        else if (arg == "--socket")
            a.socket = value(socket);
        else if (arg == "--lang")
            a.lang = value(lang);
        else if (arg == "--backend")
            a.backend_name = value(backend);
        else if (arg == "--precision")
            a.precision_name = value(precision);
        else if (arg == "--no-hotkey") {
            allow(no_hotkey);
            a.hotkeys = false;
        }
        else if (arg == "--help" || arg == "-h")
            throw Usage(usage, true);
        else if (arg.rfind("-", 0) == 0 || a.command != Command::transcribe || !a.clip.empty())
            throw Usage("unexpected argument '" + arg + "'");
        else
            a.clip = arg;
    }
    if (a.command == Command::transcribe && a.clip.empty())
        throw Usage("transcribe needs a WAV file");
    if (!a.lang.empty() && !dictate::parse_language(a.lang))
        throw Usage("--lang expects auto, en, de, fr, es, it, nl or pl");
    const auto backend_choice =
        parse_backend(a.backend_name.empty() ? env_or("ANE_DICTATE_BACKEND", "whistle") : a.backend_name);
    if (!backend_choice)
        throw Usage("--backend expects whistle or parakeet");
    a.backend = *backend_choice;
    if (a.backend == dictate::Backend::whistle && !a.precision_name.empty())
        throw Usage("--precision applies only to --backend parakeet");
    if (a.backend == dictate::Backend::parakeet) {
        const auto precision_choice =
            parse_precision(a.precision_name.empty() ? env_or("ANE_DICTATE_PRECISION", "fp16") : a.precision_name);
        if (!precision_choice)
            throw Usage("--precision expects fp16, q8 or q4");
        a.precision = *precision_choice;
    }
    if (a.model.empty())
        a.model = env_or("ANE_DICTATE_MODEL",
                         env_or("HOME", "") + "/Library/Application Support/ane-dictate/" + model_subdir(a.backend));
    if (a.socket.empty())
        a.socket = env_or("ANE_DICTATE_SOCKET", dictate::default_socket());
    return a;
}

// Sends `line` to the daemon and returns the text after "OK"; throws on "ERR" or if no daemon listens and
// `required`.
std::optional<std::string> call(const Args &a, const std::string &line, bool required = true) {
    const auto reply = dictate::request(a.socket, line);
    if (!reply) {
        if (!required)
            return std::nullopt;
        throw std::runtime_error("no daemon on " + a.socket + "; run 'ane-dictate serve'");
    }
    if (*reply == "OK")
        return std::string();
    if (reply->rfind("OK ", 0) == 0)
        return reply->substr(3);
    if (reply->rfind("ERR ", 0) == 0)
        throw std::runtime_error(reply->substr(4));
    throw std::runtime_error("unexpected reply '" + *reply + "'");
}

void print(const std::string &text) {
    if (!text.empty())
        std::printf("%s\n", text.c_str());
}

std::string with_lang(std::string line, const std::string &lang) { return lang.empty() ? line : line + " " + lang; }

void transcribe(const Args &a) {
    char resolved[PATH_MAX];
    if (!realpath(a.clip.c_str(), resolved))
        throw std::runtime_error(a.clip + ": " + std::strerror(errno));
    const std::string path = resolved;
    if (path.find_first_of("\r\n") != std::string::npos)
        throw std::runtime_error(a.clip + ": path contains a line break");
    // An explicit language keeps the trailing word unambiguous for paths that end in a language code.
    const std::string lang = a.lang.empty() ? "auto" : a.lang;
    if (const auto text = call(a, "TRANSCRIBE " + path + " " + lang, false))
        return print(*text);
    const auto samples = dictate::read_wav(path);
    const auto transcriber = dictate::make_transcriber(a.backend, a.model, a.precision);
    print((*transcriber)(samples, *dictate::parse_language(lang)));
}
} // namespace

int main(int argc, char **argv) try {
    std::signal(SIGPIPE, SIG_IGN);
    const auto a = parse(argc, argv);
    switch (a.command) {
    case Command::serve:
        dictate::serve({a.backend, a.precision, a.model, a.socket,
                        *dictate::parse_language(a.lang.empty() ? "auto" : a.lang), a.hotkeys});
        return 0;
    case Command::start:
        call(a, "START");
        return 0;
    case Command::stop:
        print(*call(a, with_lang("STOP", a.lang)));
        return 0;
    case Command::abort:
        call(a, "ABORT");
        return 0;
    case Command::status:
        print(*call(a, "STATUS"));
        return 0;
    case Command::transcribe:
        transcribe(a);
        return 0;
    }
    return 1;
} catch (const Usage &error) {
    const std::string message = error.what();
    std::fputs((message.back() == '\n' ? message : message + "\n").c_str(), error.help ? stdout : stderr);
    return error.help ? 0 : 2;
} catch (const std::exception &error) {
    std::fprintf(stderr, "ane-dictate: %s\n", error.what());
    return 1;
}
