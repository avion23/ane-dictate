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

    // Adds the boost of every token that continues a hotword to `logits[0 .. vocab_plus_blank - 1]`; true if any
    // logit changed.
    //
    // The hotwords `state` is inside are the node itself and its failure chain: each suffix of the emitted tokens
    // that is a hotword prefix, the longest first, the root (a hotword may start) last. A token on several of them
    // is boosted once, by the longest. Without the chain, a word that merely shares its first token with some
    // hotword would switch off the boost of the hotword that follows it.
    //
    // An edge's boost grows with the evidence behind it (a hotword of boost b, `depth` tokens already matched):
    //   depth == 0: b if the token is the whole hotword; else 0.25 * b for the hotword as the user wrote it and 0
    //               for the case variants derived from it. The first piece of a longer hotword is often one
    //               letter ("▁C" of CoreML, "▁A" of Ane-dictate); at full boost it re-cases and replaces ordinary
    //               words that start with it.
    //   depth >= 1: min(b * (1 + 0.75 * depth), 6).
    // A boost only applies where the acoustics allow the token: logits[token] >= blank_logit - 6 from the root,
    // blank_logit - 8 inside a hotword, with blank_logit = logits[vocab_plus_blank - 1].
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
    // Whether a node on the failure chain from `from` up to, not including, `until` has an edge for `token_id`.
    bool continues_longer_match(int from, int until, int token_id) const noexcept;

    std::vector<Node> nodes_;
    std::vector<Edge> edges_;
    std::vector<CompiledReplacement> replacements_;
};

} // namespace dictate::parakeet
