#include "asr/bundle_manifest.hpp"
#include "asr/transcriber.hpp"
#include "cli/batch.hpp"
#include "cli/download.hpp"
#include "core/audio_io.hpp"
#include "core/config.hpp"
#include "core/transcript.hpp"
#include "core/types.hpp"
#include "daemon/ipc.hpp"
#include "daemon/server.hpp"
#include "platform/macos.hpp"

#include <cctype>
#include <cerrno>
#include <climits>
#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <optional>
#include <stdexcept>
#include <string>
#include <system_error>
#include <vector>

namespace {
namespace fs = std::filesystem;

constexpr char default_backend[] = "parakeet-ane";

constexpr char usage[] =
    "usage: ane-dictate serve [--backend B] [--precision P] [--model DIR] [--socket PATH] [--lang LANG] [--vocab PATH] [--no-hotkey]\n"
    "       ane-dictate download [--backend B] [--precision P] [--stock] [--allow-metered] [--model TARGET|DIR]\n"
    "       ane-dictate doctor [--socket PATH]\n"
    "       ane-dictate start|abort|status [--socket PATH]\n"
    "       ane-dictate stop [--socket PATH] [--lang LANG]\n"
    "       ane-dictate reload-vocab [--socket PATH] [--vocab PATH]\n"
    "       ane-dictate transcribe [--format txt|srt|vtt|json|md] [--output FILE | --output-dir DIR] [-r] [--quiet]\n"
    "                              [--backend B] [--precision P] [--model DIR] [--socket PATH] [--lang LANG]\n"
    "                              [--vocab PATH] FILE-OR-DIR...\n"
    "       ane-dictate --version\n"
    "  Local live dictation on Apple silicon. 'serve' keeps the speech model warm and records the microphone\n"
    "  between 'start' and 'stop'. Unless --no-hotkey, F18 or Ctrl+Cmd+D toggles live dictation typed at the\n"
    "  cursor (with a non-activating HUD) and Escape cancels it. 'download' fetches SHA-256-verified ANE bundles\n"
    "  over unmetered Wi-Fi: Parakeet CoreML Q4 by default, or Cohere Transcribe 2.0 via --model cohere\n"
    "  (--precision q8|q4), cohere-q8, cohere-q4, cohere-nano, or --backend cohere-coreml (pass --backend\n"
    "  parakeet-ane for raw safetensors, --stock for upstream, --allow-metered for Hotspot/cellular). 'doctor'\n"
    "  checks models, daemon, and Accessibility.\n"
    "  'transcribe' writes the transcript of every recording it is given: WAV, M4A, MP3, FLAC, CAF, AIFF and whatever\n"
    "  else Core Audio decodes, of any length (hours of audio take the memory of seconds), and every audio file of\n"
    "  a directory (-r, --recursive: and of the directories below it). --format: txt (default; a paragraph a line),\n"
    "  srt and vtt (subtitles), json (segments and words with timestamps) or md. The transcript goes to standard\n"
    "  output, to --output FILE (-o; one recording) or to --output-dir DIR as NAME.txt|srt|vtt|json|md; progress\n"
    "  goes to standard error (--quiet, -q: none). One file without --format prints its text on one line.\n"
    "  B: cohere-coreml (Cohere Transcribe 2.0 2.0B/Nano via CoreML ANE + CPU INT8 GQA, default when exported),\n"
    "     parakeet-coreml (Parakeet TDT 0.6B v3 via CoreML ANE + CPU INT8),\n"
    "     parakeet-ane (Parakeet TDT 0.6B v3 on ANE + CPU INT8, 0% GPU, fallback default; alias: parakeet),\n"
    "     parakeet-mlx (Parakeet TDT 0.6B v3 on GPU via MLX + CPU INT8), or whistle (Whistle on ANE);\n"
    "     defaults to $ANE_DICTATE_BACKEND.\n"
    "  P: q8 (default for cohere-coreml when coreml_q8 exists, and parakeet-ane) or q4; defaults to $ANE_DICTATE_PRECISION.\n"
    "  LANG: auto (default) or comma-separated active codes across 30 languages (25 European + ar,ja,ko,vi,zh).\n"
    "  --model defaults to $ANE_DICTATE_MODEL, config, or ~/Library/Application Support/ane-dictate/{cohere|cohere-nano|parakeet|model}.\n"
    "  --socket defaults to $ANE_DICTATE_SOCKET, config, or $TMPDIR/ane-dictate.sock.\n"
    "  --vocab defaults to $ANE_DICTATE_VOCAB, config, or ~/.config/ane-dictate/vocab.{json,txt}.\n"
    "  Optional config file: $ANE_DICTATE_CONFIG or ~/.config/ane-dictate/config (key = value:\n"
    "  backend, precision, lang, model, socket, vocab, hotkey, max_minutes). Precedence: CLI > env > config > defaults.\n";

struct Usage : std::runtime_error {
    bool help;
    explicit Usage(const std::string &message, bool help = false) : std::runtime_error(message), help(help) {}
};

enum class Command { serve, download, doctor, start, stop, abort, status, reload_vocab, transcribe, version };
enum Option : unsigned {
    model = 1,
    socket = 2,
    lang = 4,
    no_hotkey = 8,
    backend = 16,
    precision = 32,
    stock = 64,
    vocab = 128,
    batch = 256,         // what to transcribe and where the transcripts go
    allow_metered = 512, // opt-in download over Personal Hotspot / cellular / Low Data Mode
};

struct Args {
    Command command;
    std::string model, socket, lang, backend_name, precision_name, vocab;
    std::vector<std::string> inputs; // transcribe: recordings and directories of them
    std::string output, output_dir;
    bool recursive = false, quiet = false;
    std::optional<dictate::TranscriptFormat> format; // of --format; unset: txt, or the one line of a single file
    bool hotkeys = true, explicit_model = false, explicit_no_hotkey = false, stock = false, explicit_vocab = false;
    bool allow_metered = false;
    dictate::Backend backend = dictate::Backend::parakeet_ane;
    dictate::Precision precision = dictate::Precision::q8;
    dictate::CohereBundleVariant cohere_variant = dictate::CohereBundleVariant::full_2b;
    dictate::Config config{};
};

struct CohereDownloadPreset {
    dictate::CohereBundleVariant variant;
    std::optional<dictate::Precision> fixed_precision;
    const char *default_subdir;
};

std::optional<CohereDownloadPreset> parse_cohere_download_preset(std::string_view value) {
    if (value == "cohere")
        return CohereDownloadPreset{dictate::CohereBundleVariant::full_2b, std::nullopt, "cohere"};
    if (value == "cohere-q8")
        return CohereDownloadPreset{dictate::CohereBundleVariant::full_2b, dictate::Precision::q8, "cohere"};
    if (value == "cohere-q4")
        return CohereDownloadPreset{dictate::CohereBundleVariant::full_2b, dictate::Precision::q4, "cohere"};
    if (value == "cohere-nano" || value == "cohere-nano-q4")
        return CohereDownloadPreset{dictate::CohereBundleVariant::nano, dictate::Precision::q4, "cohere-nano"};
    return std::nullopt;
}

struct Spec {
    const char *name;
    Command command;
    unsigned options;
};
constexpr Spec specs[] = {
    {"serve", Command::serve, model | socket | lang | no_hotkey | backend | precision | vocab},
    {"download", Command::download, model | backend | precision | stock | allow_metered},
    {"doctor", Command::doctor, model | socket | backend | precision},
    {"start", Command::start, socket},
    {"stop", Command::stop, socket | lang},
    {"abort", Command::abort, socket},
    {"status", Command::status, socket},
    {"reload-vocab", Command::reload_vocab, socket | vocab},
    {"transcribe", Command::transcribe, model | socket | lang | backend | precision | vocab | batch},
};

std::string env_or(const char *name, std::string fallback) {
    const char *value = std::getenv(name);
    return value && *value ? value : std::move(fallback);
}

std::optional<fs::path> try_default_model_dir(const char *subdir) {
    const std::string home = env_or("HOME", "");
    if (home.empty())
        return std::nullopt;
    return fs::path(home + "/Library/Application Support/ane-dictate/" + subdir);
}

std::string default_model_dir(const char *subdir) {
    if (const auto dir = try_default_model_dir(subdir))
        return dir->string();
    throw std::runtime_error("HOME is unset; pass --model DIR or set ANE_DICTATE_MODEL");
}

bool has_coreml_bundle(const fs::path &root, dictate::Precision prec,
                       std::optional<dictate::ModelFamily> expected_family = std::nullopt) {
    if (root.empty())
        return false;
    const auto info = dictate::inspect_coreml_bundle(root.string(), prec);
    if (!info.has_value())
        return false;
    if (expected_family.has_value() && info->family != *expected_family)
        return false;
    const char *other_sub = (prec == dictate::Precision::q8) ? "coreml_q4" : "coreml_q8";
    if (fs::path(info->bundle_dir).filename() == other_sub)
        return false;
    return true;
}

const char *preferred_cohere_subdir() {
    if (const auto full_dir = try_default_model_dir("cohere")) {
        if (has_coreml_bundle(*full_dir, dictate::Precision::q8, dictate::ModelFamily::cohere) ||
            has_coreml_bundle(*full_dir, dictate::Precision::q4, dictate::ModelFamily::cohere)) {
            return "cohere";
        }
    }
    return "cohere-nano";
}

const char *model_subdir(dictate::Backend backend) {
    switch (backend) {
    case dictate::Backend::parakeet_ane:
    case dictate::Backend::parakeet_coreml:
    case dictate::Backend::parakeet_mlx:
        return "parakeet";
    case dictate::Backend::cohere_coreml:
        return preferred_cohere_subdir();
    case dictate::Backend::whistle:
        return "model";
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
            // An empty value (an unset shell variable, say) must not silently select the default instead.
            if (i + 1 >= argc || !*argv[i + 1])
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
        else if (arg == "--vocab") {
            a.vocab = value(vocab);
            a.explicit_vocab = true;
        } else if (arg == "--no-hotkey") {
            allow(no_hotkey);
            a.hotkeys = false;
            a.explicit_no_hotkey = true;
        } else if (arg == "--stock") {
            allow(stock);
            a.stock = true;
        } else if (arg == "--allow-metered") {
            allow(allow_metered);
            a.allow_metered = true;
        } else if (arg == "--format") {
            a.format = dictate::parse_transcript_format(value(batch));
            if (!a.format)
                throw Usage("--format expects txt, srt, vtt, json or md");
        } else if (arg == "--output" || arg == "-o")
            a.output = value(batch);
        else if (arg == "--output-dir")
            a.output_dir = value(batch);
        else if (arg == "--recursive" || arg == "-r") {
            allow(batch);
            a.recursive = true;
        } else if (arg == "--quiet" || arg == "-q") {
            allow(batch);
            a.quiet = true;
        } else if (arg == "--help" || arg == "-h")
            throw Usage(usage, true);
        else if (arg.rfind("-", 0) == 0 || a.command != Command::transcribe)
            throw Usage("unexpected argument '" + arg + "'");
        else
            a.inputs.push_back(arg);
    }
    if (a.command == Command::transcribe && a.inputs.empty())
        throw Usage("transcribe needs an audio file or a directory of them");
    if (!a.output.empty() && !a.output_dir.empty())
        throw Usage("--output and --output-dir exclude each other");
    a.config = dictate::load_config();
    if (a.config.backend && !dictate::parse_backend(*a.config.backend))
        throw std::runtime_error(a.config.path + ": backend expects parakeet-ane, parakeet-coreml, parakeet-mlx, cohere-coreml or whistle");
    if (a.config.precision && !dictate::parse_precision(*a.config.precision))
        throw std::runtime_error(a.config.path + ": precision expects q8 or q4");
    if (a.config.lang && !dictate::LanguageMask::parse(*a.config.lang))
        throw std::runtime_error(a.config.path + ": lang expects auto or comma-separated en,de,fr,es,it,nl,pl");
    if (!a.explicit_no_hotkey && a.config.hotkey)
        a.hotkeys = *a.config.hotkey;
    if (a.lang.empty() && a.command != Command::stop && a.config.lang)
        a.lang = *a.config.lang;
    if (a.command == Command::stop && !a.lang.empty() && !dictate::parse_language(a.lang))
        throw Usage("--lang for stop expects auto, en, de, fr, es, it, nl or pl");
    if (!a.lang.empty() && !dictate::LanguageMask::parse(a.lang))
        throw Usage("--lang expects auto or comma-separated en,de,fr,es,it,nl,pl");
    const auto cohere_download_preset =
        (a.command == Command::download && a.explicit_model) ? parse_cohere_download_preset(a.model) : std::nullopt;
    if (cohere_download_preset.has_value()) {
        if (!a.backend_name.empty()) {
            const auto explicit_backend = dictate::parse_backend(a.backend_name);
            if (!explicit_backend)
                throw Usage("--backend expects parakeet-ane, parakeet-coreml, parakeet-mlx, cohere-coreml or whistle");
            if (*explicit_backend != dictate::Backend::cohere_coreml)
                throw Usage("--model " + a.model + " conflicts with --backend " + a.backend_name);
        }
        if (a.stock)
            throw Usage("--stock applies only to raw Parakeet safetensors (--backend parakeet-ane or parakeet-mlx)");
        a.backend = dictate::Backend::cohere_coreml;
        a.cohere_variant = cohere_download_preset->variant;
        if (!a.precision_name.empty()) {
            const auto parsed_prec = dictate::parse_precision(a.precision_name);
            if (!parsed_prec)
                throw Usage("--precision expects q8 or q4");
            if (cohere_download_preset->fixed_precision.has_value() &&
                *parsed_prec != *cohere_download_preset->fixed_precision) {
                throw Usage("--model " + a.model + " requires --precision " +
                            (*cohere_download_preset->fixed_precision == dictate::Precision::q8 ? "q8" : "q4"));
            }
            a.precision = *parsed_prec;
        } else if (cohere_download_preset->fixed_precision.has_value()) {
            a.precision = *cohere_download_preset->fixed_precision;
        } else {
            const std::string env_prec = env_or("ANE_DICTATE_PRECISION", "q8");
            const auto parsed_prec = dictate::parse_precision(env_prec);
            if (!parsed_prec)
                throw Usage("--precision expects q8 or q4");
            a.precision = *parsed_prec;
        }
        a.model = default_model_dir(cohere_download_preset->default_subdir);
    } else if (spec->options & backend) {
        const std::string env_model = env_or("ANE_DICTATE_MODEL", "");
        const std::string explicit_or_env = !a.model.empty() ? a.model : env_model;
        fs::path probe_cohere_dir;
        fs::path probe_parakeet_dir;
        if (!explicit_or_env.empty()) {
            probe_cohere_dir = explicit_or_env;
            probe_parakeet_dir = explicit_or_env;
        } else if (a.config.model) {
            probe_cohere_dir = *a.config.model;
            probe_parakeet_dir = *a.config.model;
        } else {
            if (const auto d = try_default_model_dir(preferred_cohere_subdir()))
                probe_cohere_dir = *d;
            if (const auto d = try_default_model_dir("parakeet"))
                probe_parakeet_dir = *d;
        }
        const bool cohere_installed =
            !probe_cohere_dir.empty() &&
            (has_coreml_bundle(probe_cohere_dir, dictate::Precision::q8, dictate::ModelFamily::cohere) ||
             has_coreml_bundle(probe_cohere_dir, dictate::Precision::q4, dictate::ModelFamily::cohere));
        const bool q4_installed =
            !probe_parakeet_dir.empty() &&
            has_coreml_bundle(probe_parakeet_dir, dictate::Precision::q4, dictate::ModelFamily::parakeet);
        const std::string auto_backend =
            (a.command == Command::download)
                ? (a.stock ? "parakeet-ane" : "parakeet-coreml")
                : (cohere_installed ? "cohere-coreml" : (q4_installed ? "parakeet-coreml" : default_backend));
        const std::string backend_fallback =
            (a.command == Command::download && a.stock) ? auto_backend : a.config.backend.value_or(auto_backend);
        const auto backend_choice = dictate::parse_backend(
            a.backend_name.empty() ? env_or("ANE_DICTATE_BACKEND", backend_fallback) : a.backend_name);
        if (!backend_choice)
            throw Usage("--backend expects parakeet-ane, parakeet-coreml, parakeet-mlx, cohere-coreml or whistle");
        a.backend = *backend_choice;
        if (a.command == Command::download) {
            if (a.backend == dictate::Backend::whistle)
                throw Usage("whistle bundles are exported via export/, not 'ane-dictate download'");
            if (a.stock && (a.backend == dictate::Backend::parakeet_coreml ||
                            a.backend == dictate::Backend::cohere_coreml))
                throw Usage("--stock applies only to raw Parakeet safetensors (--backend parakeet-ane or parakeet-mlx)");
        }
        if (a.backend == dictate::Backend::whistle) {
            if (!a.precision_name.empty())
                throw Usage("--precision applies only to Parakeet and Cohere backends");
        } else {
            // Do not inherit a config precision (e.g. q4 for parakeet-mlx) when CLI --backend switched backends.
            const bool same_config_backend =
                a.backend_name.empty() ||
                (a.config.backend && dictate::parse_backend(*a.config.backend) == a.backend);
            fs::path cohere_probe = !a.model.empty() ? fs::path(a.model) : fs::path(env_model);
            if (cohere_probe.empty() && a.backend == dictate::Backend::cohere_coreml) {
                if (a.config.model)
                    cohere_probe = *a.config.model;
                else if (const auto d = try_default_model_dir(preferred_cohere_subdir()))
                    cohere_probe = *d;
            }
            const bool cohere_has_q8 =
                !cohere_probe.empty() &&
                has_coreml_bundle(cohere_probe, dictate::Precision::q8, dictate::ModelFamily::cohere);
            const char *auto_prec =
                (a.backend == dictate::Backend::cohere_coreml)
                    ? ((a.command == Command::download || cohere_has_q8) ? "q8" : "q4")
                    : ((a.backend == dictate::Backend::parakeet_mlx || a.backend == dictate::Backend::parakeet_coreml)
                           ? "q4"
                           : "q8");
            const std::string precision_fallback =
                (same_config_backend && a.config.precision) ? *a.config.precision : auto_prec;
            const auto precision_choice = dictate::parse_precision(
                a.precision_name.empty() ? env_or("ANE_DICTATE_PRECISION", precision_fallback) : a.precision_name);
            if (!precision_choice)
                throw Usage("--precision expects q8 or q4");
            if (a.backend == dictate::Backend::parakeet_ane && *precision_choice == dictate::Precision::q4)
                throw Usage("precision 'q4' is supported only with --backend parakeet-coreml or parakeet-mlx");
            a.precision = *precision_choice;
        }
    }
    if (a.model.empty() && (spec->options & model)) {
        a.model = env_or("ANE_DICTATE_MODEL", "");
        if (a.model.empty()) {
            const char *subdir =
                a.command == Command::download
                    ? (a.backend == dictate::Backend::cohere_coreml ? "cohere" : "parakeet")
                    : model_subdir(a.backend);
            if (a.command != Command::download && a.config.model) {
                a.model = *a.config.model;
            } else if (a.command == Command::doctor) {
                if (const auto d = try_default_model_dir(subdir))
                    a.model = d->string();
            } else {
                a.model = default_model_dir(subdir);
            }
        }
    }
    if (a.socket.empty())
        a.socket = env_or("ANE_DICTATE_SOCKET", a.config.socket.value_or(dictate::ipc::default_socket()));
    if (a.vocab.empty() && (spec->options & vocab) && a.command != Command::reload_vocab)
        a.vocab = env_or("ANE_DICTATE_VOCAB", a.config.vocab.value_or(dictate::default_vocab_path()));
    else if (a.vocab.empty() && a.command == Command::reload_vocab)
        a.vocab = env_or("ANE_DICTATE_VOCAB", a.config.vocab.value_or(""));
    return a;
}

std::optional<std::string> call(const Args &a, const std::string &line, bool required = true) {
    const auto reply = dictate::ipc::request(a.socket, line);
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

// Whether the weights in `dir` are the downloaded ones or were rewritten by `ane-weights fix`, which leaves a
// patch_manifest.json naming its transform steps and the SHA-256 of the model it wrote. A brief look, not a JSON
// parse: the checksum is not recomputed (2.5 GB), and a manifest without the two fields is reported as such rather
// than guessed at.
const char *model_origin(const fs::path &dir) {
    std::ifstream file(dir / "patch_manifest.json");
    if (!file)
        return "ready (stock)";
    const std::string manifest((std::istreambuf_iterator<char>(file)), std::istreambuf_iterator<char>());
    const size_t steps = manifest.find("\"steps\"");
    if (steps == std::string::npos || manifest.find("\"output_sha256\"") == std::string::npos)
        return "ready (unrecognized patch_manifest.json)";
    // "steps": [ { ... } ] names at least one transform; "steps": [] changed nothing.
    const size_t open = manifest.find('[', steps);
    const size_t first = open == std::string::npos ? open : manifest.find_first_not_of(" \t\r\n", open + 1);
    return first != std::string::npos && manifest[first] == '{' ? "ready (custom ANE-patched)" : "ready (stock)";
}

const char *backend_label(dictate::Backend b) {
    switch (b) {
    case dictate::Backend::parakeet_ane:
        return "parakeet-ane";
    case dictate::Backend::parakeet_coreml:
        return "parakeet-coreml";
    case dictate::Backend::parakeet_mlx:
        return "parakeet-mlx";
    case dictate::Backend::cohere_coreml:
        return "cohere-coreml";
    case dictate::Backend::whistle:
        return "whistle";
    }
    return "unknown";
}

void doctor(const Args &a) {
    std::printf("ane-dictate %s\n", ANE_DICTATE_VERSION);
    std::printf("binary:        %s\n", dictate::executable_path().c_str());
    std::printf("config:        %s (%s)\n", a.config.path.empty() ? "(none)" : a.config.path.c_str(),
                a.config.loaded ? "loaded" : "not set, using defaults");
    const char *active_model = a.model.empty() ? "HOME unset" : a.model.c_str();
    if (a.backend == dictate::Backend::whistle) {
        std::printf("active:        %s (%s)\n", backend_label(a.backend), active_model);
    } else {
        std::printf("active:        %s [%s] (%s)\n", backend_label(a.backend),
                    a.precision == dictate::Precision::q8 ? "q8" : "q4", active_model);
    }
    bool has_cohere = false;
    for (const auto &[label, sub] :
         {std::pair{"cohere:        ", "cohere"}, std::pair{"cohere-nano:   ", "cohere-nano"}}) {
        const auto c_root = try_default_model_dir(sub);
        if (!c_root) {
            std::printf("%sunknown (HOME is unset)\n", label);
            continue;
        }
        std::string ready;
        for (const auto &[tag, prec] :
             {std::pair{"q4", dictate::Precision::q4}, std::pair{"q8", dictate::Precision::q8}}) {
            if (has_coreml_bundle(*c_root, prec, dictate::ModelFamily::cohere)) {
                if (!ready.empty())
                    ready += ", ";
                ready += tag;
                has_cohere = true;
            }
        }
        const std::string missing_hint =
            std::string("not installed — run 'ane-dictate download --model ") + sub + "'";
        std::printf("%s%s (%s)\n", label,
                    ready.empty() ? missing_hint.c_str() : ("ready [" + ready + "]").c_str(), c_root->c_str());
    }
    const auto parakeet_dir = try_default_model_dir("parakeet");
    std::string coreml_ready;
    bool has_q4 = false;
    if (parakeet_dir) {
        for (const auto &[tag, prec] :
             {std::pair{"q4", dictate::Precision::q4}, std::pair{"q8", dictate::Precision::q8}}) {
            if (has_coreml_bundle(*parakeet_dir, prec, dictate::ModelFamily::parakeet)) {
                if (!coreml_ready.empty())
                    coreml_ready += ", ";
                coreml_ready += tag;
                if (prec == dictate::Precision::q4)
                    has_q4 = true;
            }
        }
    }
    const bool cohere_default = has_cohere;
    const bool parakeet_coreml_default = !has_cohere && has_q4;
    const bool parakeet_ane_default = !has_cohere && !has_q4;
#ifdef ANE_DICTATE_MLX
    std::printf("backends:      cohere-coreml (CoreML ANE + CPU INT8 GQA, 0%% GPU%s), "
                "parakeet-coreml (CoreML ANE + CPU INT8, 0%% GPU%s), "
                "parakeet-ane (raw MIL ANE + CPU INT8, 0%% GPU%s), "
                "parakeet-mlx (MLX GPU + CPU INT8), whistle (ANE + CPU INT8)\n",
                cohere_default ? ", default" : "", parakeet_coreml_default ? ", default" : "",
                parakeet_ane_default ? ", default" : "");
#else
    std::printf("backends:      cohere-coreml (CoreML ANE + CPU INT8 GQA, 0%% GPU%s), "
                "parakeet-coreml (CoreML ANE + CPU INT8, 0%% GPU%s), "
                "parakeet-ane (raw MIL ANE + CPU INT8, 0%% GPU%s), "
                "whistle (ANE + CPU INT8; built without MLX)\n",
                cohere_default ? ", default" : "", parakeet_coreml_default ? ", default" : "",
                parakeet_ane_default ? ", default" : "");
#endif
    if (!parakeet_dir) {
        std::printf("coreml:        unknown (HOME is unset)\n");
        std::printf("parakeet:      unknown (HOME is unset)\n");
    } else {
        std::printf("coreml:        %s (%s)\n",
                    coreml_ready.empty() ? "missing — run 'ane-dictate download'"
                                         : ("ready [" + coreml_ready + "]").c_str(),
                    parakeet_dir->c_str());
        std::error_code ec;
        const bool has_parakeet =
            fs::exists(*parakeet_dir / "model.safetensors", ec) && fs::exists(*parakeet_dir / "tokenizer.vocab", ec);
        std::printf("parakeet:      %s (%s)\n",
                    has_parakeet ? model_origin(*parakeet_dir)
                                 : (coreml_ready.empty() ? "missing — run 'ane-dictate download --backend parakeet-ane'"
                                                         : "optional (for parakeet-ane / parakeet-mlx)"),
                    parakeet_dir->c_str());
    }
    const auto whistle_dir = try_default_model_dir("model");
    if (!whistle_dir) {
        std::printf("whistle:       unknown (HOME is unset)\n");
    } else {
        std::error_code ec;
        const bool has_whistle =
            fs::exists(*whistle_dir / "encoder.mil", ec) && fs::exists(*whistle_dir / "weight.bin", ec) &&
            fs::exists(*whistle_dir / "decoder.bin", ec) && fs::exists(*whistle_dir / "vocab.bin", ec);
        std::printf("whistle:       %s (%s)\n", has_whistle ? "ready" : "not exported (optional)",
                    whistle_dir->c_str());
    }
    const auto reply = dictate::ipc::request(a.socket, "STATUS");
    std::printf("daemon:        %s (%s)\n", reply ? reply->c_str() : "not running — run 'brew services start ane-dictate'",
                a.socket.c_str());
    const std::string ax_status =
        dictate::format_accessibility_status(dictate::accessibility_trusted(), reply, dictate::executable_path());
    std::printf("accessibility: %s\n", ax_status.c_str());
}

// The transcript of `input` from the warm daemon, if one is running and takes the file: it reads mono 16 kHz WAV
// up to daemon_inline_wav_max_bytes whole into its memory and with dictation waiting meanwhile. nullopt for anything else.
std::optional<std::string> daemon_transcript(const Args &a, const std::string &input, const std::string &lang) {
    std::error_code ec;
    const fs::path file(input);
    std::string ext = file.extension().string();
    for (char &c : ext)
        c = char(std::tolower(static_cast<unsigned char>(c)));
    // Larger files fall back to local streaming transcription in constant memory.
    constexpr uintmax_t daemon_inline_wav_max_bytes = 64ULL * 1024 * 1024;
    if (ext != ".wav" || !fs::is_regular_file(file, ec) || fs::file_size(file, ec) > daemon_inline_wav_max_bytes)
        return std::nullopt;
    char resolved[PATH_MAX];
    if (!realpath(input.c_str(), resolved))
        return std::nullopt;
    const std::string path = resolved;
    if (path.find_first_of("\r\n") != std::string::npos) // the socket protocol is one line
        return std::nullopt;
    const auto reply = dictate::ipc::request(a.socket, "TRANSCRIBE " + path + " " + lang);
    if (!reply)
        return std::nullopt;
    if (*reply == "OK")
        return std::string();
    if (reply->rfind("OK ", 0) == 0)
        return reply->substr(3);
    return std::nullopt; // a WAV the daemon refuses (stereo, 44.1 kHz) is decoded here
}

int transcribe(const Args &a) {
    const std::string lang = a.lang.empty() ? "auto" : a.lang;
    std::error_code ec;
    // One file, nothing said about format or destination: its text on one line, as this command has always printed
    // it, and from the warm daemon when the caller did not override backend, precision, model or vocabulary.
    const bool plain = a.inputs.size() == 1 && !a.format && a.output.empty() && a.output_dir.empty() && !a.recursive &&
                       !fs::is_directory(a.inputs.front(), ec);
    const bool env_override = !env_or("ANE_DICTATE_BACKEND", "").empty() ||
                              !env_or("ANE_DICTATE_PRECISION", "").empty() ||
                              !env_or("ANE_DICTATE_MODEL", "").empty() ||
                              !env_or("ANE_DICTATE_VOCAB", "").empty();
    const auto mask = *dictate::LanguageMask::parse(lang);
    const bool single_or_auto = lang.find(',') == std::string::npos;
    const bool use_daemon = plain && single_or_auto && !env_override && a.backend_name.empty() &&
                            a.precision_name.empty() && !a.explicit_model && !a.explicit_vocab;
    if (use_daemon) {
        if (const auto text = daemon_transcript(a, a.inputs.front(), lang)) {
            print(*text);
            return 0;
        }
    }
    dictate::BatchOptions options;
    options.inputs = a.inputs;
    options.recursive = a.recursive;
    options.format = plain ? dictate::TranscriptFormat::line : a.format.value_or(dictate::TranscriptFormat::txt);
    options.output = a.output;
    options.output_dir = a.output_dir;
    options.quiet = a.quiet;
    options.language = mask.primary_or_detect();
    options.active_languages = mask;
    // Before the model is loaded: a mistyped path fails at once.
    const auto jobs = dictate::plan_batch(options);
    const auto transcriber = dictate::make_transcriber(a.backend, a.model, a.precision);
    transcriber->set_active_languages(mask);
    if (!a.vocab.empty())
        transcriber->set_vocab(a.vocab);
    return dictate::run_batch(options, jobs, *transcriber);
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
        if (a.backend == dictate::Backend::cohere_coreml)
            dictate::download_cohere_coreml(a.model, a.cohere_variant, a.precision, a.allow_metered);
        else if (a.backend == dictate::Backend::parakeet_coreml)
            dictate::download_parakeet_coreml(a.model, a.precision, a.allow_metered);
        else
            dictate::download_parakeet(a.model, a.stock, a.allow_metered);
        return 0;
    case Command::doctor:
        doctor(a);
        return 0;
    case Command::serve: {
        const auto mask = *dictate::LanguageMask::parse(a.lang.empty() ? "auto" : a.lang);
        dictate::serve({a.backend, a.precision, a.model, a.socket, mask.primary_or_detect(), a.hotkeys,
                        a.config.max_minutes.value_or(0), a.vocab, mask});
        return 0;
    }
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
    case Command::reload_vocab:
        print(*call(a, a.vocab.empty() ? "RELOAD_VOCAB" : "RELOAD_VOCAB " + a.vocab));
        return 0;
    case Command::transcribe:
        return transcribe(a);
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
