#pragma once
#include "asr/parakeet/vocab_config.hpp"
#include "core/types.hpp"

#include <cstddef>
#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

namespace dictate::parakeet {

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
    HotwordTrie(const std::vector<std::string> &pieces, const VocabConfig &vocab_cfg) { compile(pieces, vocab_cfg); }

    void compile(const std::vector<std::string> &pieces, const VocabConfig &vocab_cfg);

    bool empty() const noexcept { return nodes_.empty(); }
    size_t node_count() const noexcept { return nodes_.size(); }
    size_t edge_count() const noexcept { return edges_.size(); }
    size_t replacement_count() const noexcept { return replacements_.size(); }

    // Adds the boost of every token that continues a hotword to `logits[0 .. vocab_plus_blank - 1]`; true if any
    // logit changed.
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
    bool continues_longer_match(int from, int until, int token_id) const noexcept;

    std::vector<Node> nodes_;
    std::vector<Edge> edges_;
    std::vector<CompiledReplacement> replacements_;
};

} // namespace dictate::parakeet
