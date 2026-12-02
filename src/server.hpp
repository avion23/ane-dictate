#pragma once
#include "decoder.hpp"
#include "encoder.hpp"
#include "frontend.hpp"

#include <optional>
#include <string>
#include <string_view>
#include <vector>

namespace dictate {
// "auto" selects detection; otherwise one of whistle::language_codes.
std::optional<whistle::Language> parse_language(std::string_view code);
// $DARWIN_USER_TEMP_DIR/ane-dictate.sock
std::string default_socket();

// Frontend -> ANE encoder -> CPU decoder, compiled and loaded once.
class Transcriber {
  public:
    struct Timing {
        double frontend_ms, encoder_ms, decoder_ms;
        size_t chunks;
    };

  private:
    whistle::Encoder encoder_;
    whistle::Decoder decoder_;
    whistle::Frontend frontend_;
    std::vector<float> mel_, embeddings_;
    Timing timing_{};

  public:
    explicit Transcriber(const std::string &model_dir);
    // Transcribes clips longer than 30 s in pieces cut at the quietest point of the last 8 s of each 30 s window,
    // joined by a space; the text is one line.
    std::string operator()(const std::vector<float> &samples, whistle::Language language);
    const Timing &timing() const { return timing_; }
};

struct ServeOptions {
    std::string model, socket;
    whistle::Language language;
    bool hotkeys;
};
// Serves the line protocol on a Unix socket until SIGINT or SIGTERM, and with `hotkeys` live dictation typed at the
// cursor while toggled by F18 or Ctrl+Cmd+D; throws if it cannot start.
void serve(const ServeOptions &options);

// Sends one request line and returns the reply line without its newline, or nothing if no daemon listens.
std::optional<std::string> request(const std::string &socket, const std::string &line);
} // namespace dictate
