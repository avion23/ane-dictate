#pragma once
#include <istream>
#include <string>
#include <utility>
#include <vector>

namespace dictate::parakeet {

struct HotwordEntry {
    std::string phrase;
    float boost = 2.5f;
};

struct VocabConfig {
    float default_boost = 2.5f;
    std::vector<HotwordEntry> hotwords;
    std::vector<std::pair<std::string, std::string>> replacements;
};

// Parses plain-text or JSON vocabulary rules from `in`, throwing std::runtime_error with `origin:line: reason` on
// malformed input.
// - Plain text: '#' comment lines, blank lines skipped, 'phrase' (uses default_boost), 'phrase +3.5' (explicit boost),
//   'wrong => Right' (replacement pair + auto-registers 'Right' as a hotword).
// - JSON (first non-whitespace byte '{', or `force_json`): {"boost": <float>, "hotwords": ["...", {"phrase": "...",
//   "boost": ...}], "replacements": {"wrong": "Right"}}.
VocabConfig parse_vocab_config(std::istream &in, const std::string &origin, bool force_json = false);

// Reads and parses a plain-text (.txt) or JSON (.json) vocabulary file from `path`.
VocabConfig load_vocab_config(const std::string &path);

} // namespace dictate::parakeet
