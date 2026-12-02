#include "audio.hpp"
#include "config.hpp"
#include "macos.hpp"
#include "server.hpp"

#include <CommonCrypto/CommonDigest.h>
#include <cerrno>
#include <climits>
#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <optional>
#include <spawn.h>
#include <stdexcept>
#include <string>
#include <sys/wait.h>
#include <vector>

extern char **environ;

namespace {
namespace fs = std::filesystem;

#ifdef ANE_DICTATE_MLX
constexpr char default_backend[] = "parakeet";
#else
constexpr char default_backend[] = "whistle";
#endif

constexpr char usage[] =
    "usage: ane-dictate serve [--backend B] [--precision P] [--model DIR] [--socket PATH] [--lang LANG] [--no-hotkey]\n"
    "       ane-dictate download [--model DIR]\n"
    "       ane-dictate doctor [--socket PATH]\n"
    "       ane-dictate start|abort|status [--socket PATH]\n"
    "       ane-dictate stop [--socket PATH] [--lang LANG]\n"
    "       ane-dictate transcribe [--backend B] [--precision P] [--model DIR] [--socket PATH] [--lang LANG] CLIP.wav\n"
    "       ane-dictate --version\n"
    "  Local live dictation on Apple silicon. 'serve' keeps the speech model warm and records the microphone\n"
    "  between 'start' and 'stop'. Unless --no-hotkey, F18 or Ctrl+Cmd+D toggles live dictation typed at the\n"
    "  cursor (with a non-activating HUD) and Escape cancels it. 'download' fetches and SHA-256-verifies Parakeet\n"
    "  TDT 0.6B v3 weights. 'doctor' checks models, daemon, and Accessibility permission.\n"
    "  B: parakeet (Parakeet TDT 0.6B v3 on GPU via MLX + CPU INT8 decoder, default) or whistle (Whistle on ANE);\n"
    "  defaults to $ANE_DICTATE_BACKEND. P: q8 (default), fp16 or q4 weights, parakeet only; defaults to\n"
    "  $ANE_DICTATE_PRECISION.\n"
    "  LANG: auto (default), en, de, fr, es, it, nl, pl. Parakeet detects 25 European languages itself and\n"
    "  ignores a fixed LANG.\n"
    "  --model defaults to $ANE_DICTATE_MODEL, config, or ~/Library/Application Support/ane-dictate/{parakeet|model}.\n"
    "  --socket defaults to $ANE_DICTATE_SOCKET, config, or $TMPDIR/ane-dictate.sock.\n"
    "  Optional config file: $ANE_DICTATE_CONFIG or ~/.config/ane-dictate/config (key = value:\n"
    "  backend, precision, lang, model, socket, hotkey). Precedence: CLI > env > config > defaults.\n";

struct Usage : std::runtime_error {
    bool help;
    explicit Usage(const std::string &message, bool help = false) : std::runtime_error(message), help(help) {}
};

enum class Command { serve, download, doctor, start, stop, abort, status, transcribe, version };
enum Option : unsigned { model = 1, socket = 2, lang = 4, no_hotkey = 8, backend = 16, precision = 32 };

struct Args {
    Command command;
    std::string model, socket, lang, clip, backend_name, precision_name;
    bool hotkeys = true, explicit_model = false, explicit_no_hotkey = false;
    dictate::Backend backend = dictate::Backend::parakeet;
    dictate::Precision precision = dictate::Precision::q8;
    dictate::Config config{};
};

struct Spec {
    const char *name;
    Command command;
    unsigned options;
};
constexpr Spec specs[] = {
    {"serve", Command::serve, model | socket | lang | no_hotkey | backend | precision},
    {"download", Command::download, model},
    {"doctor", Command::doctor, socket},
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

std::string default_model_dir(const char *subdir) {
    const std::string home = env_or("HOME", "");
    if (home.empty())
        throw std::runtime_error("HOME is unset; pass --model DIR or set ANE_DICTATE_MODEL");
    return home + "/Library/Application Support/ane-dictate/" + subdir;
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
    if (!std::strcmp(argv[1], "--version") || !std::strcmp(argv[1], "-v")) {
        Args a{};
        a.command = Command::version;
        return a;
    }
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
        if (arg == "--model") {
            a.model = value(model);
            a.explicit_model = true;
        } else if (arg == "--socket")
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
            a.explicit_no_hotkey = true;
        } else if (arg == "--help" || arg == "-h")
            throw Usage(usage, true);
        else if (arg.rfind("-", 0) == 0 || a.command != Command::transcribe || !a.clip.empty())
            throw Usage("unexpected argument '" + arg + "'");
        else
            a.clip = arg;
    }
    if (a.command == Command::transcribe && a.clip.empty())
        throw Usage("transcribe needs a WAV file");
    a.config = dictate::load_config();
    if (a.config.backend && !parse_backend(*a.config.backend))
        throw std::runtime_error(a.config.path + ": backend expects whistle or parakeet");
    if (a.config.precision && !parse_precision(*a.config.precision))
        throw std::runtime_error(a.config.path + ": precision expects fp16, q8 or q4");
    if (a.config.lang && !dictate::parse_language(*a.config.lang))
        throw std::runtime_error(a.config.path + ": lang expects auto, en, de, fr, es, it, nl or pl");
    if (!a.explicit_no_hotkey && a.config.hotkey)
        a.hotkeys = *a.config.hotkey;
    if (a.lang.empty() && a.command != Command::stop && a.config.lang)
        a.lang = *a.config.lang;
    if (!a.lang.empty() && !dictate::parse_language(a.lang))
        throw Usage("--lang expects auto, en, de, fr, es, it, nl or pl");
    const std::string backend_fallback = a.config.backend.value_or(default_backend);
    const auto backend_choice =
        parse_backend(a.backend_name.empty() ? env_or("ANE_DICTATE_BACKEND", backend_fallback) : a.backend_name);
    if (!backend_choice)
        throw Usage("--backend expects whistle or parakeet");
    a.backend = *backend_choice;
    if (a.backend == dictate::Backend::whistle) {
        if (!a.precision_name.empty())
            throw Usage("--precision applies only to --backend parakeet");
        a.precision = dictate::Precision::fp16;
    }
    if (a.backend == dictate::Backend::parakeet) {
        const std::string precision_fallback = a.config.precision.value_or("q8");
        const auto precision_choice = parse_precision(
            a.precision_name.empty() ? env_or("ANE_DICTATE_PRECISION", precision_fallback) : a.precision_name);
        if (!precision_choice)
            throw Usage("--precision expects fp16, q8 or q4");
        a.precision = *precision_choice;
    }
    if (a.model.empty()) {
        const char *subdir = a.command == Command::download ? "parakeet" : model_subdir(a.backend);
        const std::string model_fallback =
            (a.command != Command::download && a.config.model) ? *a.config.model : default_model_dir(subdir);
        a.model = env_or("ANE_DICTATE_MODEL", model_fallback);
    }
    if (a.socket.empty())
        a.socket = env_or("ANE_DICTATE_SOCKET", a.config.socket.value_or(dictate::default_socket()));
    return a;
}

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

std::string sha256_file(const fs::path &path) {
    std::ifstream file(path, std::ios::binary);
    if (!file)
        throw std::runtime_error(path.string() + ": cannot open");
    CC_SHA256_CTX ctx{};
    CC_SHA256_Init(&ctx);
    std::vector<char> buf(1 << 20);
    while (file.read(buf.data(), std::streamsize(buf.size())) || file.gcount() > 0)
        CC_SHA256_Update(&ctx, buf.data(), CC_LONG(file.gcount()));
    unsigned char digest[CC_SHA256_DIGEST_LENGTH];
    CC_SHA256_Final(digest, &ctx);
    char hex[CC_SHA256_DIGEST_LENGTH * 2 + 1];
    for (int i = 0; i < CC_SHA256_DIGEST_LENGTH; ++i)
        std::snprintf(hex + 2 * i, 3, "%02x", digest[i]);
    return hex;
}

void run_curl(const std::string &url, const fs::path &dest) {
    std::string dest_str = dest.string();
    char *argv[] = {
        const_cast<char *>("/usr/bin/curl"), const_cast<char *>("-fL"),     const_cast<char *>("-C"),
        const_cast<char *>("-"),             const_cast<char *>("--progress-bar"),
        const_cast<char *>("-o"),            dest_str.data(),               const_cast<char *>(url.c_str()),
        nullptr,
    };
    pid_t pid = 0;
    const int rc = posix_spawn(&pid, "/usr/bin/curl", nullptr, nullptr, argv, environ);
    if (rc != 0)
        throw std::runtime_error(std::string("posix_spawn(/usr/bin/curl): ") + std::strerror(rc));
    int status = 0;
    while (waitpid(pid, &status, 0) < 0 && errno == EINTR) {}
    if (!WIFEXITED(status) || WEXITSTATUS(status) != 0)
        throw std::runtime_error("download failed for " + url);
}

void download_parakeet(const std::string &dir_str) {
    struct Asset {
        const char *name, *url, *sha256;
    };
    constexpr Asset assets[] = {
        {"model.safetensors",
         "https://huggingface.co/mlx-community/parakeet-tdt-0.6b-v3/resolve/main/model.safetensors",
         "05e01c7f396c298cf7d23f61da7b504adeab698f0aaeafd9c82d198625464592"},
        {"tokenizer.vocab",
         "https://huggingface.co/mlx-community/parakeet-tdt-0.6b-v3/resolve/main/tokenizer.vocab",
         "41130ff456706304a1adec782ccc9e003c4d417e8e324353d281be958cac4e17"},
    };
    const fs::path dir(dir_str);
    fs::create_directories(dir);
    for (const auto &asset : assets) {
        const fs::path dest = dir / asset.name;
        if (fs::exists(dest) && sha256_file(dest) == asset.sha256) {
            std::printf("ok  %s (already verified)\n", dest.c_str());
            continue;
        }
        const fs::path part = dir / (std::string(asset.name) + ".part");
        std::printf("downloading %s -> %s\n", asset.name, dest.c_str());
        run_curl(asset.url, part);
        const auto got = sha256_file(part);
        if (got != asset.sha256)
            throw std::runtime_error(std::string(asset.name) + ": SHA-256 mismatch (got " + got + ", expected " +
                                     asset.sha256 + "); remove " + part.string() + " and retry");
        fs::rename(part, dest);
        std::printf("ok  %s (SHA-256 verified)\n", dest.c_str());
    }
}

void doctor(const Args &a) {
    std::printf("ane-dictate %s\n", ANE_DICTATE_VERSION);
    std::printf("binary:        %s\n", dictate::executable_path().c_str());
    std::printf("config:        %s (%s)\n", a.config.path.empty() ? "(none)" : a.config.path.c_str(),
                a.config.loaded ? "loaded" : "not set, using defaults");
#ifdef ANE_DICTATE_MLX
    std::printf("backends:      parakeet (MLX GPU + CPU INT8, default), whistle (ANE + CPU INT8)\n");
#else
    std::printf("backends:      whistle (ANE + CPU INT8, default; built without MLX)\n");
#endif
    const fs::path parakeet_dir = default_model_dir("parakeet");
    const bool has_parakeet =
        fs::exists(parakeet_dir / "model.safetensors") && fs::exists(parakeet_dir / "tokenizer.vocab");
    std::printf("parakeet:      %s (%s)\n", has_parakeet ? "ready" : "missing — run 'ane-dictate download'",
                parakeet_dir.c_str());
    const fs::path whistle_dir = default_model_dir("model");
    const bool has_whistle =
        fs::exists(whistle_dir / "encoder.mil") && fs::exists(whistle_dir / "weight.bin") &&
        fs::exists(whistle_dir / "decoder.bin") && fs::exists(whistle_dir / "vocab.bin");
    std::printf("whistle:       %s (%s)\n", has_whistle ? "ready" : "not exported (optional)", whistle_dir.c_str());
    const auto reply = dictate::request(a.socket, "STATUS");
    std::printf("daemon:        %s (%s)\n", reply ? reply->c_str() : "not running — run 'brew services start ane-dictate'",
                a.socket.c_str());
    std::printf("accessibility: %s\n",
                dictate::accessibility_trusted()
                    ? "trusted (note: daemon must also be trusted at its Cellar binary path)"
                    : "not trusted — allow binary in System Settings -> Privacy & Security -> Accessibility");
}

void transcribe(const Args &a) {
    char resolved[PATH_MAX];
    if (!realpath(a.clip.c_str(), resolved))
        throw std::runtime_error(a.clip + ": " + std::strerror(errno));
    const std::string path = resolved;
    if (path.find_first_of("\r\n") != std::string::npos)
        throw std::runtime_error(a.clip + ": path contains a line break");
    const std::string lang = a.lang.empty() ? "auto" : a.lang;
    // Only reuse the warm daemon when the caller did not explicitly override backend, precision, or model.
    const bool use_daemon = a.backend_name.empty() && a.precision_name.empty() && !a.explicit_model;
    if (use_daemon) {
        if (const auto text = call(a, "TRANSCRIBE " + path + " " + lang, false))
            return print(*text);
    }
    const auto samples = dictate::read_wav(path);
    const auto transcriber = dictate::make_transcriber(a.backend, a.model, a.precision);
    print((*transcriber)(samples, *dictate::parse_language(lang)));
}
} // namespace

int main(int argc, char **argv) try {
    std::signal(SIGPIPE, SIG_IGN);
    const auto a = parse(argc, argv);
    switch (a.command) {
    case Command::version:
        std::printf("ane-dictate %s\n", ANE_DICTATE_VERSION);
        return 0;
    case Command::download:
        download_parakeet(a.model);
        return 0;
    case Command::doctor:
        doctor(a);
        return 0;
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
