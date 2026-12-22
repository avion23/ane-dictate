#include "asr/bundle_manifest.hpp"
#include "asr/coreml_backend.hpp"
#include "asr/long_audio.hpp"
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

#include <algorithm>
#include <cerrno>
#include <chrono>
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

constexpr char usage[] =
    "usage: ane-dictate serve [--backend B] [--precision P] [--model DIR] [--socket PATH] [--lang LANG] [--vocab PATH] [--no-hotkey] [--no-hud] [--voice-commands]\n"
    "       ane-dictate bench [--mode pipelined|serial] [--repeat N] [--warmup N] [--backend B] [--precision P] [--model DIR] [--lang LANG] [--vocab PATH] FILE...\n"
    "       ane-dictate download [--backend B] [--precision P] [--allow-metered] [--model TARGET|DIR]\n"
    "       ane-dictate doctor [--socket PATH] [--trace]\n"
    "       ane-dictate start|abort|status [--socket PATH]\n"
    "       ane-dictate stop [--socket PATH] [--lang LANG]\n"
    "       ane-dictate reload-vocab [--socket PATH] [--vocab PATH]\n"
    "       ane-dictate transcribe [--format txt|srt|vtt|json|md] [--output FILE | --output-dir DIR] [-r] [--quiet]\n"
    "                              [--backend B] [--precision P] [--model DIR] [--socket PATH] [--lang LANG]\n"
    "                              [--vocab PATH] FILE-OR-DIR...\n"
    "       ane-dictate --version\n"
    "  Local live dictation on Apple silicon. 'serve' keeps the speech model warm and records the microphone\n"
    "  between 'start' and 'stop'. Unless --no-hotkey, F18 or Ctrl+Cmd+D toggles live dictation typed at the\n"
    "  cursor (with a non-activating HUD) and Escape cancels it. 'download' fetches SHA-256-verified Cohere\n"
    "  Transcribe 2.0 CoreML ANE bundle over unmetered Wi-Fi: 2.0B Q4 by default (--model cohere / cohere-q4;\n"
    "  pass --allow-metered for Hotspot/cellular). 'doctor' checks models, daemon, and Accessibility.\n"
    "  'transcribe' writes the transcript of every recording it is given: WAV, M4A, MP3, FLAC, CAF, AIFF and whatever\n"
    "  else Core Audio decodes, of any length (hours of audio take the memory of seconds), and every audio file of\n"
    "  a directory (-r, --recursive: and of the directories below it). --format: txt (default; a paragraph a line),\n"
    "  srt and vtt (subtitles), json (segments and words with timestamps) or md. The transcript goes to standard\n"
    "  output, to --output FILE (-o; one recording) or to --output-dir DIR as NAME.txt|srt|vtt|json|md; progress\n"
    "  goes to standard error (--quiet, -q: none). One file without --format prints its text on one line.\n"
    "  B: cohere-coreml (Cohere Transcribe 2.0 2.0B via CoreML ANE + CPU INT8 GQA, 0% GPU; alias: cohere);\n"
    "     defaults to $ANE_DICTATE_BACKEND.\n"
    "  P: q4 (unified Cohere Transcribe 2.0 Q4; defaults to $ANE_DICTATE_PRECISION or q4).\n"
    "  LANG: auto (default) or comma-separated active codes across 14 languages (ar,de,el,en,es,fr,it,ja,ko,nl,pl,pt,vi,zh).\n"
    "  --model defaults to $ANE_DICTATE_MODEL, config, or ~/Library/Application Support/ane-dictate/cohere.\n"
    "  --socket defaults to $ANE_DICTATE_SOCKET, config, or $TMPDIR/ane-dictate.sock.\n"
    "  --vocab defaults to $ANE_DICTATE_VOCAB, config, or ~/.config/ane-dictate/vocab.{json,txt}.\n"
    "  Optional config file: $ANE_DICTATE_CONFIG or ~/.config/ane-dictate/config (key = value:\n"
    "  backend, precision, lang, model, socket, vocab, hotkey, voice_commands, max_minutes). Precedence: CLI > env > config > defaults.\n";

struct Usage : std::runtime_error {
    bool help;
    explicit Usage(const std::string &message, bool help = false) : std::runtime_error(message), help(help) {}
};

enum class Command { serve, bench, download, doctor, start, stop, abort, status, reload_vocab, transcribe, version };
enum Option : unsigned {
    model = 1,
    socket = 2,
    lang = 4,
    no_hotkey = 8,
    backend = 16,
    precision = 32,
    vocab = 64,
    batch = 128,          // what to transcribe and where the transcripts go
    allow_metered = 256,  // opt-in download over Personal Hotspot / cellular / Low Data Mode
    voice_commands = 512, // opt-in bilingual voice editing commands ("new line", "scratch that", ...)
    trace = 1024,         // doctor --trace: dump live daemon's recent diagnostic ring JSON
    no_hud = 2048,        // serve --no-hud: headless daemon without AppKit HUD
    repeat_opt = 4096,    // bench --repeat N
    warmup_opt = 8192,    // bench --warmup N
    bench_mode = 16384,   // bench --mode pipelined|serial
};

struct Args {
    Command command;
    std::string model, socket, lang, backend_name, precision_name, vocab;
    std::string bench_mode_name = "pipelined";
    std::vector<std::string> inputs; // transcribe: recordings and directories of them
    std::string output, output_dir;
    bool recursive = false, quiet = false;
    std::optional<dictate::TranscriptFormat> format; // of --format; unset: txt, or the one line of a single file
    bool hotkeys = true, no_hud = false, explicit_model = false, explicit_no_hotkey = false, explicit_vocab = false;
    bool voice_commands = false, explicit_voice_commands = false, trace = false;
    bool allow_metered = false;
    int repeat = 1;
    int warmup = 1;
    dictate::Backend backend = dictate::Backend::cohere_coreml;
    dictate::Precision precision = dictate::Precision::q4;
    dictate::Config config{};
};

struct CohereDownloadPreset {
    std::optional<dictate::Precision> fixed_precision;
    const char *default_subdir;
};

constexpr char kPrecisionErr[] = "precision expects q4 (unified Cohere Transcribe 2.0 Q4; q8 bundle precision was retired)";

constexpr std::pair<std::string_view, CohereDownloadPreset> kDownloadPresets[] = {
    {"cohere", {std::nullopt, "cohere"}},
    {"cohere-q4", {dictate::Precision::q4, "cohere"}},
};

constexpr std::optional<CohereDownloadPreset> parse_cohere_download_preset(std::string_view value) noexcept {
    for (const auto &[name, preset] : kDownloadPresets) {
        if (value == name)
            return preset;
    }
    return std::nullopt;
}

static_assert(parse_cohere_download_preset("cohere-q4")->fixed_precision == dictate::Precision::q4 &&
              !parse_cohere_download_preset("cohere-q8").has_value());

struct Spec {
    std::string_view name;
    Command command;
    unsigned options;
};
constexpr Spec specs[] = {
    {"serve", Command::serve, model | socket | lang | no_hotkey | no_hud | backend | precision | vocab | voice_commands},
    {"bench", Command::bench, model | lang | backend | precision | vocab | repeat_opt | warmup_opt | bench_mode},
    {"download", Command::download, model | backend | precision | allow_metered},
    {"doctor", Command::doctor, model | socket | backend | precision | trace},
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

bool has_coreml_bundle(const fs::path &root, dictate::Precision prec) {
    return !root.empty() && dictate::has_valid_coreml_bundle(root.string(), prec);
}

constexpr const char *preferred_cohere_subdir() noexcept { return "cohere"; }

void tokenize_cli_args(int argc, char **argv, const Spec &spec, Args &a) {
    for (int i = 2; i < argc; ++i) {
        const std::string_view arg = argv[i];
        const auto allow = [&](Option option) {
            if (!(spec.options & option))
                throw Usage(std::string(arg) + " does not apply to '" + std::string(spec.name) + "'");
        };
        const auto value = [&](Option option) {
            allow(option);
            // An empty value (an unset shell variable, say) must not silently select the default instead.
            if (i + 1 >= argc || !*argv[i + 1])
                throw Usage(std::string(arg) + " needs a value");
            return std::string(argv[++i]);
        };
        if (arg == "--model") {
            a.model = value(model);
            a.explicit_model = true;
        } else if (arg == "--socket") {
            a.socket = value(socket);
        } else if (arg == "--lang") {
            a.lang = value(lang);
        } else if (arg == "--backend") {
            a.backend_name = value(backend);
        } else if (arg == "--precision") {
            a.precision_name = value(precision);
        } else if (arg == "--vocab") {
            a.vocab = value(vocab);
            a.explicit_vocab = true;
        } else if (arg == "--no-hotkey") {
            allow(no_hotkey);
            a.hotkeys = false;
            a.explicit_no_hotkey = true;
        } else if (arg == "--no-hud") {
            allow(no_hud);
            a.no_hud = true;
        } else if (arg == "--mode") {
            a.bench_mode_name = value(bench_mode);
            if (a.bench_mode_name != "pipelined" && a.bench_mode_name != "serial")
                throw Usage("--mode expects pipelined or serial");
        } else if (arg == "--repeat") {
            const std::string raw = value(repeat_opt);
            char *end = nullptr;
            const long v = std::strtol(raw.c_str(), &end, 10);
            if (!end || *end != '\0' || v <= 0 || v > 1000)
                throw Usage("--repeat expects an integer between 1 and 1000");
            a.repeat = int(v);
        } else if (arg == "--warmup") {
            const std::string raw = value(warmup_opt);
            char *end = nullptr;
            const long v = std::strtol(raw.c_str(), &end, 10);
            if (!end || *end != '\0' || v < 0 || v > 100)
                throw Usage("--warmup expects an integer between 0 and 100");
            a.warmup = int(v);
        } else if (arg == "--voice-commands") {
            allow(voice_commands);
            a.voice_commands = true;
            a.explicit_voice_commands = true;
        } else if (arg == "--trace") {
            allow(trace);
            a.trace = true;
        } else if (arg == "--allow-metered") {
            allow(allow_metered);
            a.allow_metered = true;
        } else if (arg == "--format") {
            a.format = dictate::parse_transcript_format(value(batch));
            if (!a.format)
                throw Usage("--format expects txt, srt, vtt, json or md");
        } else if (arg == "--output" || arg == "-o") {
            a.output = value(batch);
        } else if (arg == "--output-dir") {
            a.output_dir = value(batch);
        } else if (arg == "--recursive" || arg == "-r") {
            allow(batch);
            a.recursive = true;
        } else if (arg == "--quiet" || arg == "-q") {
            allow(batch);
            a.quiet = true;
        } else if (arg == "--help" || arg == "-h") {
            throw Usage(usage, true);
        } else if (dictate::starts_with(arg, "-") || (a.command != Command::transcribe && a.command != Command::bench)) {
            throw Usage("unexpected argument '" + std::string(arg) + "'");
        } else {
            a.inputs.emplace_back(arg);
        }
    }
    if (a.command == Command::transcribe && a.inputs.empty())
        throw Usage("transcribe needs an audio file or a directory of them");
    if (a.command == Command::bench && a.inputs.empty())
        throw Usage("bench needs at least one audio file");
    if (!a.output.empty() && !a.output_dir.empty())
        throw Usage("--output and --output-dir exclude each other");
}

void apply_and_validate_config(Args &a, const Spec &spec) {
    a.config = dictate::load_config();

    if (!a.explicit_no_hotkey && a.config.hotkey)
        a.hotkeys = *a.config.hotkey;
    if (!a.explicit_voice_commands && a.config.voice_commands)
        a.voice_commands = *a.config.voice_commands;
    if ((spec.options & lang) && a.lang.empty() && a.command != Command::stop && a.config.lang) {
        if (!dictate::LanguageMask::parse(*a.config.lang))
            throw std::runtime_error(a.config.path + ": lang expects auto or comma-separated supported ISO 639-1 codes");
        a.lang = *a.config.lang;
    }

    if (a.command == Command::stop && !a.lang.empty() && !dictate::parse_language(a.lang))
        throw Usage("--lang for stop expects auto or a supported ISO 639-1 language code");
    if (!a.lang.empty() && !dictate::LanguageMask::parse(a.lang))
        throw Usage("--lang expects auto or comma-separated supported ISO 639-1 language codes");
}

void apply_download_preset(Args &a, const CohereDownloadPreset &preset) {
    if (!a.backend_name.empty() && !dictate::parse_backend(a.backend_name))
        throw Usage("--backend expects cohere-coreml (alias: cohere)");
    a.backend = dictate::Backend::cohere_coreml;
    if (!a.precision_name.empty()) {
        const auto parsed_prec = dictate::parse_precision(a.precision_name);
        if (!parsed_prec)
            throw Usage(std::string("--") + kPrecisionErr);
        if (preset.fixed_precision.has_value() && *parsed_prec != *preset.fixed_precision) {
            throw Usage("--model " + a.model + " requires --precision " +
                        dictate::precision_name(*preset.fixed_precision));
        }
        a.precision = *parsed_prec;
    } else if (preset.fixed_precision.has_value()) {
        a.precision = *preset.fixed_precision;
    } else {
        const auto parsed_prec = dictate::parse_precision(env_or("ANE_DICTATE_PRECISION", "q4"));
        if (!parsed_prec)
            throw Usage(std::string("--") + kPrecisionErr);
        a.precision = *parsed_prec;
    }
    a.model = default_model_dir(preset.default_subdir);
}

void resolve_backend_and_precision(Args &a, const Spec &spec) {
    if (a.command == Command::download && a.explicit_model) {
        if (const auto preset = parse_cohere_download_preset(a.model)) {
            apply_download_preset(a, *preset);
            return;
        }
    }
    if (!(spec.options & backend))
        return;

    const std::string env_backend = env_or("ANE_DICTATE_BACKEND", "");
    if (!a.backend_name.empty()) {
        const auto backend_choice = dictate::parse_backend(a.backend_name);
        if (!backend_choice)
            throw Usage("--backend expects cohere-coreml (alias: cohere)");
        a.backend = *backend_choice;
    } else if (!env_backend.empty()) {
        const auto backend_choice = dictate::parse_backend(env_backend);
        if (!backend_choice)
            throw Usage("--backend expects cohere-coreml (alias: cohere)");
        a.backend = *backend_choice;
    } else if (a.config.backend) {
        const auto backend_choice = dictate::parse_backend(*a.config.backend);
        if (!backend_choice)
            throw std::runtime_error(a.config.path + ": backend expects cohere-coreml (alias: cohere)");
        a.backend = *backend_choice;
    }

    const std::string env_precision = env_or("ANE_DICTATE_PRECISION", "");
    if (!a.precision_name.empty()) {
        const auto precision_choice = dictate::parse_precision(a.precision_name);
        if (!precision_choice)
            throw Usage(std::string("--") + kPrecisionErr);
        a.precision = *precision_choice;
    } else if (!env_precision.empty()) {
        const auto precision_choice = dictate::parse_precision(env_precision);
        if (!precision_choice)
            throw Usage(std::string("--") + kPrecisionErr);
        a.precision = *precision_choice;
    } else if (a.config.precision) {
        const auto precision_choice = dictate::parse_precision(*a.config.precision);
        if (!precision_choice)
            throw std::runtime_error(a.config.path + ": " + kPrecisionErr);
        a.precision = *precision_choice;
    }
}

void resolve_default_paths(Args &a, const Spec &spec) {
    if (a.model.empty() && (spec.options & model)) {
        a.model = env_or("ANE_DICTATE_MODEL", "");
        if (a.model.empty()) {
            const char *subdir = (a.command == Command::download) ? "cohere" : preferred_cohere_subdir();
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
    if (a.vocab.empty() && (spec.options & vocab) && a.command != Command::reload_vocab)
        a.vocab = env_or("ANE_DICTATE_VOCAB", a.config.vocab.value_or(dictate::default_vocab_path()));
    else if (a.vocab.empty() && a.command == Command::reload_vocab)
        a.vocab = env_or("ANE_DICTATE_VOCAB", a.config.vocab.value_or(""));
}

// Precedence pipeline: CLI flags > environment variables > config file > local bundle defaults.
Args parse(int argc, char **argv) {
    if (argc < 2)
        throw Usage(usage);
    const std::string_view cmd_arg = argv[1];
    if (cmd_arg == "--version" || cmd_arg == "-v") {
        Args a{};
        a.command = Command::version;
        return a;
    }
    const Spec *spec = nullptr;
    for (const auto &s : specs) {
        if (cmd_arg == s.name) {
            spec = &s;
            break;
        }
    }
    if (!spec && (cmd_arg == "--help" || cmd_arg == "-h"))
        throw Usage(usage, true);
    if (!spec)
        throw Usage("unknown command '" + std::string(cmd_arg) + "'\n" + usage);

    Args a{};
    a.command = spec->command;
    tokenize_cli_args(argc, argv, *spec, a);
    apply_and_validate_config(a, *spec);
    resolve_backend_and_precision(a, *spec);
    resolve_default_paths(a, *spec);
    return a;
}

std::string unwrap_ipc_reply(std::string_view reply) {
    if (reply == "OK")
        return {};
    if (dictate::starts_with(reply, "OK "))
        return std::string(reply.substr(3));
    if (dictate::starts_with(reply, "ERR "))
        throw std::runtime_error(std::string(reply.substr(4)));
    throw std::runtime_error("unexpected reply '" + std::string(reply) + "'");
}

std::optional<std::string> call(const Args &a, const std::string &line, bool required = true) {
    const auto reply = dictate::ipc::request(a.socket, line);
    if (!reply) {
        if (!required)
            return std::nullopt;
        throw std::runtime_error("no daemon on " + a.socket + "; run 'ane-dictate serve'");
    }
    return unwrap_ipc_reply(*reply);
}

void print(const std::string &text) {
    if (!text.empty())
        std::printf("%s\n", text.c_str());
}

std::string with_lang(std::string line, const std::string &lang) { return lang.empty() ? line : line + " " + lang; }

int run_doctor_trace(const std::string &socket_path) {
    const auto reply = dictate::ipc::request(socket_path, "TRACE");
    if (!reply) {
        std::fprintf(stderr,
                     "ane-dictate: daemon offline (%s) — run 'ane-dictate serve' or 'brew services start ane-dictate'\n",
                     socket_path.c_str());
        return 1;
    }
    try {
        std::printf("%s\n", unwrap_ipc_reply(*reply).c_str());
        return 0;
    } catch (const std::exception &e) {
        std::fprintf(stderr, "ane-dictate: %s\n", e.what());
        return 1;
    }
}

void print_installed_bundles() {
    constexpr const char *label = "cohere:        ";
    const auto root = try_default_model_dir("cohere");
    if (!root) {
        std::printf("%sunknown (HOME is unset)\n", label);
        return;
    }
    const bool ready = has_coreml_bundle(*root, dictate::Precision::q4);
    const char *missing_hint = "not installed — run 'ane-dictate download'";
    std::printf("%s%s (%s)\n", label, ready ? "ready [q4]" : missing_hint, root->c_str());
}

int doctor(const Args &a) {
    if (a.trace)
        return run_doctor_trace(a.socket);

    const std::string cli_bin = dictate::executable_path();
    const auto peer = dictate::ipc::request_with_peer(a.socket, "STATUS");
    const std::optional<std::string> reply = peer ? std::optional<std::string>(peer->reply) : std::nullopt;
    const pid_t daemon_pid = peer ? peer->peer_pid : 0;
    const std::string daemon_bin = daemon_pid > 0 ? dictate::process_executable_path(daemon_pid) : std::string{};
    std::error_code fs_ec;
    const bool daemon_on_disk = daemon_bin.empty() || fs::exists(fs::path(daemon_bin), fs_ec);
    const bool bin_mismatch = !daemon_bin.empty() && daemon_bin != cli_bin;
    const std::string effective_bin = (!daemon_bin.empty() && daemon_on_disk) ? daemon_bin : cli_bin;
    const dictate::BinaryCodeSignInfo target_cs = dictate::inspect_code_signature(effective_bin);
    const std::optional<dictate::BinaryCodeSignInfo> cli_mismatch_cs =
        bin_mismatch ? std::optional<dictate::BinaryCodeSignInfo>(dictate::inspect_code_signature(cli_bin))
                     : std::nullopt;

    std::printf("ane-dictate %s\n", ANE_DICTATE_VERSION);
    std::printf("binary:        %s\n", cli_bin.c_str());
    if (!daemon_bin.empty() && (bin_mismatch || !daemon_on_disk)) {
        std::printf("daemon binary: %s (%s)\n", daemon_bin.c_str(),
                    !daemon_on_disk ? "missing on disk after upgrade — restart daemon"
                                    : "differs from CLI binary above");
    }
    std::printf("codesign:      %s\n", dictate::format_codesign_status(target_cs, cli_mismatch_cs).c_str());
    std::printf("config:        %s (%s)\n", a.config.path.empty() ? "(none)" : a.config.path.c_str(),
                a.config.loaded ? "loaded" : "not set, using defaults");
    const char *active_model = a.model.empty() ? "HOME unset" : a.model.c_str();
    std::printf("active:        cohere-coreml [%s] (%s)\n", dictate::precision_name(a.precision), active_model);
    print_installed_bundles();
    std::printf("backends:      cohere-coreml (CoreML ANE + CPU INT8 GQA, 0%% GPU, default)\n");
    if (reply && daemon_pid > 0) {
        std::printf("daemon:        %s (pid %d, %s)\n", reply->c_str(), int(daemon_pid), a.socket.c_str());
    } else {
        std::printf("daemon:        %s (%s)\n",
                    reply ? reply->c_str() : "not running — run 'brew services start ane-dictate'", a.socket.c_str());
    }
    dictate::DoctorAccessibilityContext ax_ctx{};
    ax_ctx.process_trusted = dictate::accessibility_trusted();
    ax_ctx.daemon_status = reply;
    ax_ctx.cli_binary_path = cli_bin;
    ax_ctx.daemon_binary_path = daemon_bin;
    ax_ctx.daemon_binary_on_disk = daemon_on_disk;
    ax_ctx.target_codesign = target_cs;
    const std::string ax_status = dictate::format_doctor_accessibility_status(ax_ctx);
    std::printf("accessibility: %s\n", ax_status.c_str());
    return 0;
}

// The transcript of `input` from the warm daemon, if one is running and takes the file: it reads mono 16 kHz WAV
// up to daemon_inline_wav_max_bytes whole into its memory and with dictation waiting meanwhile. nullopt for anything else.
std::optional<std::string> daemon_transcript(const Args &a, const std::string &input, const std::string &lang) {
    std::error_code ec;
    const fs::path file(input);
    // Larger files fall back to local streaming transcription in constant memory.
    constexpr uintmax_t daemon_inline_wav_max_bytes = 64ULL * 1024 * 1024;
    if (!dictate::equals_ascii_ci(file.extension().string(), ".wav") || !fs::is_regular_file(file, ec) ||
        fs::file_size(file, ec) > daemon_inline_wav_max_bytes)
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
    try {
        return unwrap_ipc_reply(*reply);
    } catch (const std::runtime_error &) {
        return std::nullopt; // a WAV the daemon refuses (stereo, 44.1 kHz) is decoded here
    }
}

int transcribe(const Args &a) {
    const std::string lang = a.lang.empty() ? "auto" : a.lang;
    std::error_code ec;
    // One file, nothing said about format or destination: its text on one line, as this command has always printed
    // it, and from the warm daemon when the caller did not override backend, precision, model or vocabulary.
    const bool plain = a.inputs.size() == 1 && !a.format && a.output.empty() && a.output_dir.empty() && !a.recursive &&
                       !fs::is_directory(a.inputs.front(), ec);
    bool env_override = false;
    for (const char *var :
         {"ANE_DICTATE_BACKEND", "ANE_DICTATE_PRECISION", "ANE_DICTATE_MODEL", "ANE_DICTATE_VOCAB"}) {
        if (!env_or(var, "").empty()) {
            env_override = true;
            break;
        }
    }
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
int bench(const Args &a) {
    const auto mask = *dictate::LanguageMask::parse(a.lang.empty() ? "auto" : a.lang);
    const dictate::Language lang = mask.primary_or_detect();
    const bool pipelined = (a.bench_mode_name != "serial");
    struct LoadedClip {
        std::vector<float> samples;
        double audio_sec = 0.0;
    };
    std::vector<LoadedClip> clips;
    clips.reserve(a.inputs.size());
    for (const std::string &path : a.inputs) {
        auto audio = dictate::read_wav(path);
        const double sec = double(audio.size()) / double(dictate::audio::sample_rate);
        clips.push_back({std::move(audio), sec});
    }
    const auto transcriber = dictate::make_transcriber(a.backend, a.model, a.precision);
    transcriber->set_active_languages(mask);
    if (!a.vocab.empty())
        transcriber->set_vocab(a.vocab);

    using Clock = std::chrono::steady_clock;
    const auto run_pipelined = [&](int passes, double &out_audio_sec, size_t &out_words, size_t &out_pieces,
                                   double &out_fe_ms, double &out_enc_ms, double &out_dec_ms,
                                   std::vector<double> &out_lat_ms) {
        size_t clip_idx = 0;
        size_t sample_off = 0;
        int pass_idx = 0;
        auto last_emit = Clock::now();
        const dictate::SampleSource source = [&](float *dst, size_t want) -> size_t {
            size_t written = 0;
            while (written < want && pass_idx < passes) {
                const auto &s = clips[clip_idx].samples;
                if (sample_off >= s.size()) {
                    sample_off = 0;
                    if (++clip_idx >= clips.size()) {
                        clip_idx = 0;
                        ++pass_idx;
                    }
                    continue;
                }
                const size_t n = std::min(want - written, s.size() - sample_off);
                std::memcpy(dst + written, s.data() + sample_off, n * sizeof(float));
                sample_off += n;
                written += n;
            }
            return written;
        };
        const auto res = dictate::transcribe_long(
            *transcriber, source, lang, [&](std::vector<dictate::Word> &&words, size_t /*end_sample*/) {
                const auto now = Clock::now();
                out_lat_ms.push_back(std::chrono::duration<double, std::milli>(now - last_emit).count());
                last_emit = now;
                out_words += words.size();
            });
        out_audio_sec = double(res.samples) / double(dictate::audio::sample_rate);
        out_pieces = res.pieces;
        out_fe_ms = res.frontend_ms;
        out_enc_ms = res.encoder_ms;
        out_dec_ms = res.decoder_ms;
    };

    if (pipelined) {
        if (a.warmup > 0) {
            double wu_sec = 0.0, wu_fe = 0.0, wu_enc = 0.0, wu_dec = 0.0;
            size_t wu_w = 0, wu_p = 0;
            std::vector<double> wu_lat;
            run_pipelined(a.warmup, wu_sec, wu_w, wu_p, wu_fe, wu_enc, wu_dec, wu_lat);
        }
        double total_audio_sec = 0.0, fe_ms = 0.0, enc_ms = 0.0, dec_ms = 0.0;
        size_t total_words = 0, total_pieces = 0;
        std::vector<double> piece_ms;
        const auto t_wall0 = Clock::now();
        run_pipelined(a.repeat, total_audio_sec, total_words, total_pieces, fe_ms, enc_ms, dec_ms, piece_ms);
        const double wall_sec = std::chrono::duration<double>(Clock::now() - t_wall0).count();
        std::sort(piece_ms.begin(), piece_ms.end());
        const auto pct = [&](double p) -> double {
            if (piece_ms.empty())
                return 0.0;
            const size_t idx = size_t(p * double(piece_ms.size() - 1) + 0.5);
            return piece_ms[std::min(idx, piece_ms.size() - 1)];
        };
        const double rtfx = wall_sec > 0.0 ? total_audio_sec / wall_sec : 0.0;
        const double wps = wall_sec > 0.0 ? double(total_words) / wall_sec : 0.0;
        std::printf(
            "{\"mode\":\"pipelined\",\"clips\":%zu,\"pieces\":%zu,\"repeat\":%d,\"warmup\":%d,"
            "\"total_audio_sec\":%.3f,\"total_words\":%zu,\"wall_sec\":%.4f,"
            "\"steady_state_rtfx\":%.2f,\"words_per_sec\":%.2f,"
            "\"frontend_ms\":%.2f,\"encoder_ms\":%.2f,\"decoder_ms\":%.2f,"
            "\"p50_ms\":%.2f,\"p99_ms\":%.2f,\"min_ms\":%.2f,\"max_ms\":%.2f}\n",
            clips.size(), total_pieces, a.repeat, a.warmup, total_audio_sec, total_words, wall_sec, rtfx, wps, fe_ms,
            enc_ms, dec_ms, pct(0.50), pct(0.99), piece_ms.empty() ? 0.0 : piece_ms.front(),
            piece_ms.empty() ? 0.0 : piece_ms.back());
        return 0;
    }

    for (int w = 0; w < a.warmup; ++w) {
        for (const auto &clip : clips)
            (void)transcriber->words(clip.samples.data(), clip.samples.size(), lang);
    }

    std::vector<double> clip_ms;
    clip_ms.reserve(clips.size() * size_t(a.repeat));
    double total_audio_sec = 0.0, fe_ms = 0.0, enc_ms = 0.0, dec_ms = 0.0;
    size_t total_words = 0, total_pieces = 0;
    const auto t_wall0 = Clock::now();
    for (int r = 0; r < a.repeat; ++r) {
        for (const auto &clip : clips) {
            transcriber->reset_inference_cache();
            const auto t0 = Clock::now();
            const auto words = transcriber->words(clip.samples.data(), clip.samples.size(), lang);
            const double ms = std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
            const auto &tm = transcriber->timing();
            fe_ms += tm.frontend_ms;
            enc_ms += tm.encoder_ms;
            dec_ms += tm.decoder_ms;
            total_pieces += tm.chunks;
            clip_ms.push_back(ms);
            total_audio_sec += clip.audio_sec;
            total_words += words.size();
        }
    }
    const double wall_sec = std::chrono::duration<double>(Clock::now() - t_wall0).count();
    std::sort(clip_ms.begin(), clip_ms.end());
    const auto pct = [&](double p) -> double {
        if (clip_ms.empty())
            return 0.0;
        const size_t idx = size_t(p * double(clip_ms.size() - 1) + 0.5);
        return clip_ms[std::min(idx, clip_ms.size() - 1)];
    };
    const double rtfx = wall_sec > 0.0 ? total_audio_sec / wall_sec : 0.0;
    const double wps = wall_sec > 0.0 ? double(total_words) / wall_sec : 0.0;
    std::printf(
        "{\"mode\":\"serial\",\"clips\":%zu,\"pieces\":%zu,\"repeat\":%d,\"warmup\":%d,"
        "\"total_audio_sec\":%.3f,\"total_words\":%zu,\"wall_sec\":%.4f,"
        "\"steady_state_rtfx\":%.2f,\"words_per_sec\":%.2f,"
        "\"frontend_ms\":%.2f,\"encoder_ms\":%.2f,\"decoder_ms\":%.2f,"
        "\"p50_ms\":%.2f,\"p99_ms\":%.2f,\"min_ms\":%.2f,\"max_ms\":%.2f}\n",
        clips.size(), total_pieces, a.repeat, a.warmup, total_audio_sec, total_words, wall_sec, rtfx, wps, fe_ms,
        enc_ms, dec_ms, pct(0.50), pct(0.99), clip_ms.empty() ? 0.0 : clip_ms.front(),
        clip_ms.empty() ? 0.0 : clip_ms.back());
    return 0;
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
        dictate::download_cohere_coreml(a.model, a.precision, a.allow_metered);
        return 0;
    case Command::doctor:
        return doctor(a);
    case Command::serve: {
        const auto mask = *dictate::LanguageMask::parse(a.lang.empty() ? "auto" : a.lang);
        dictate::serve({a.backend, a.precision, a.model, a.socket, mask.primary_or_detect(), a.hotkeys,
                        a.config.max_minutes.value_or(0), a.vocab, mask, a.voice_commands, 30000, a.no_hud});
        return 0;
    }
    case Command::bench:
        return bench(a);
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
