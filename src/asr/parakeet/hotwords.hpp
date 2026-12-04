#pragma once
#include "core/types.hpp"

#include <cstddef>
#include <cstdint>
#include <istream>
#include <string>
#include <string_view>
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

// Encodes `phrase` into Parakeet SentencePiece token IDs using `pieces` (0..8191).
// Splits on whitespace, prepends U+2581 ('\xE2\x96\x81') to each word, and applies SentencePiece BPE merges ordered
// by piece index (falling back to greedy longest-match when single-character pieces are absent in synthetic vocabs).
// Returns an empty vector if `phrase` is empty or contains an unencodable word/character.
std::vector<int> encode_bpe_phrase(const std::vector<std::string> &pieces, std::string_view phrase);

// Flat contiguous Aho-Corasick trie over BPE token sequences for zero-allocation hotword shallow fusion during TDT
// greedy decoding, plus case-insensitive post-detokenization word/phrase replacements.
class HotwordTrie {
  public:
    struct Edge {
        int32_t token_id;
        int32_t next_node;
        float boost;
    };

    struct Node {
        uint32_t edge_begin = 0;
        uint32_t edge_end = 0;
        int32_t fail = -1;
    };

    HotwordTrie() = default;
    HotwordTrie(const std::vector<std::string> &pieces, const VocabConfig &vocab) { compile(pieces, vocab); }

    void compile(const std::vector<std::string> &pieces, const VocabConfig &vocab);

    bool empty() const noexcept { return nodes_.empty(); }
    size_t node_count() const noexcept { return nodes_.size(); }
    size_t edge_count() const noexcept { return edges_.size(); }
    size_t replacement_count() const noexcept { return replacements_.size(); }

    // Applies outgoing boosts for `state` to `logits[0 .. vocab_plus_blank - 1]`, gated by acoustic plausibility
    // against `blank_logit = logits[vocab_plus_blank - 1]`. Adds std::clamp(edge.boost, 0.f, 6.f) only when
    // logits[edge.token_id] >= blank_logit - (state == 0 ? 6.0f : 8.0f). Returns true if any logit was modified.
    bool apply_logits(int state, float *logits, int vocab_plus_blank) const noexcept;

    // Steps the Aho-Corasick state on an emitted non-blank `token_id` with zero allocations.
    int advance(int state, int token_id) const noexcept;

    // Case-insensitive stem matching (longest match first) against `replacements`, replacing matched words with
    // canonical replacement text while preserving trailing punctuation (.,;:!?) and word timestamps/confidence.
    void apply_replacements(std::vector<Word> &words) const;

  private:
    struct CompiledReplacement {
        std::vector<std::string> pattern_lower;
        std::vector<std::string> replacement_words;
    };

    int find_edge(int node, int token_id) const noexcept;

    std::vector<Node> nodes_;
    std::vector<Edge> edges_;
    std::vector<CompiledReplacement> replacements_;
};

} // namespace dictate::parakeet
