#include "core/voice_commands.hpp"

namespace dictate {
namespace {

constexpr bool is_ascii_space(char c) noexcept {
    return c == ' ' || c == '\t' || c == '\r' || c == '\n';
}

constexpr bool is_horizontal_space(char c) noexcept {
    return c == ' ' || c == '\t';
}

constexpr bool is_ascii_letter(unsigned char c) noexcept {
    return (c >= 'A' && c <= 'Z') || (c >= 'a' && c <= 'z');
}

constexpr bool is_sentence_terminator(char c) noexcept {
    return c == '.' || c == '!' || c == '?';
}

// Strict RFC 3629 UTF-8 sequence length at text[at], or 0 if malformed/truncated/overlong/surrogate.
size_t utf8_seq_length(std::string_view text, size_t at) noexcept {
    const auto byte = [&](size_t i) noexcept { return static_cast<unsigned char>(text[i]); };
    const unsigned char lead = byte(at);
    const size_t n = lead < 0x80                ? 1
                     : lead >= 0xc2 && lead < 0xe0 ? 2
                     : lead >= 0xe0 && lead < 0xf0 ? 3
                     : lead >= 0xf0 && lead < 0xf5 ? 4
                                                   : 0;
    if (n == 0 || at + n > text.size())
        return 0;
    for (size_t i = 1; i < n; ++i) {
        if ((byte(at + i) & 0xc0) != 0x80)
            return 0;
    }
    if (n == 3 && ((lead == 0xe0 && byte(at + 1) < 0xa0) || (lead == 0xed && byte(at + 1) >= 0xa0)))
        return 0;
    if (n == 4 && ((lead == 0xf0 && byte(at + 1) < 0x90) || (lead == 0xf4 && byte(at + 1) >= 0x90)))
        return 0;
    return n;
}

uint32_t decode_utf8_cp(std::string_view text, size_t at, size_t &seq_len) noexcept {
    seq_len = utf8_seq_length(text, at);
    if (seq_len == 0) {
        seq_len = 1;
        return 0xFFFDu;
    }
    const auto b = [&](size_t offset) noexcept { return static_cast<uint32_t>(static_cast<unsigned char>(text[at + offset])); };
    switch (seq_len) {
    case 1:
        return b(0);
    case 2:
        return ((b(0) & 0x1Fu) << 6) | (b(1) & 0x3Fu);
    case 3:
        return ((b(0) & 0x0Fu) << 12) | ((b(1) & 0x3Fu) << 6) | (b(2) & 0x3Fu);
    default:
        return ((b(0) & 0x07u) << 18) | ((b(1) & 0x3Fu) << 12) | ((b(2) & 0x3Fu) << 6) | (b(3) & 0x3Fu);
    }
}

constexpr bool is_closing_wrapper_cp(uint32_t cp) noexcept {
    return cp == '"' || cp == '\'' || cp == ')' || cp == ']' || cp == '}' ||
           cp == 0x00ABu || cp == 0x00BBu ||
           cp == 0x2018u || cp == 0x2019u || cp == 0x201Bu ||
           cp == 0x201Cu || cp == 0x201Du || cp == 0x201Fu ||
           cp == 0x2039u || cp == 0x203Au ||
           cp == 0x300Bu || cp == 0x300Du || cp == 0x300Fu || cp == 0x3011u || cp == 0xFF09u;
}

std::string_view trim_ascii_whitespace(std::string_view sv) noexcept {
    while (!sv.empty() && is_ascii_space(sv.front()))
        sv.remove_prefix(1);
    while (!sv.empty() && is_ascii_space(sv.back()))
        sv.remove_suffix(1);
    return sv;
}

std::string_view trim_leading_horizontal_space(std::string_view sv) noexcept {
    while (!sv.empty() && is_horizontal_space(sv.front()))
        sv.remove_prefix(1);
    return sv;
}

// True when a span is pure trailing punctuation glued by LiveStream::Agreement::open_tail (e.g. ".", "!", ".\"").
bool is_open_tail_punct_glue(std::string_view text) noexcept {
    if (text.empty() || is_ascii_space(text.front()))
        return false;
    for (size_t at = 0; at < text.size();) {
        size_t seq_len = 0;
        const uint32_t cp = decode_utf8_cp(text, at, seq_len);
        const bool punct = cp == '.' || cp == '!' || cp == '?' || cp == ',' || cp == ';' || cp == ':' ||
                           is_closing_wrapper_cp(cp);
        if (!punct)
            return false;
        at += seq_len;
    }
    return true;
}

bool has_non_whitespace(std::string_view sv) noexcept {
    for (char c : sv) {
        if (!is_ascii_space(c))
            return true;
    }
    return false;
}

// Detects dot-separated abbreviations like "e.g.", "i.e.", "z.B.", "u.a." so they are not treated as
// sentence boundaries before a following word. Ellipses ("...") are NOT abbreviations.
bool is_abbreviation_dot(std::string_view text, size_t dot_pos) noexcept {
    if (dot_pos == 0 || text[dot_pos] != '.')
        return false;
    // Consecutive dots ("...") end a clause rather than forming an abbreviation.
    if (text[dot_pos - 1] == '.')
        return false;
    size_t i = dot_pos;
    while (i > 0 && !is_ascii_space(text[i - 1]))
        --i;
    // Look for an earlier '.' inside the same whitespace-delimited token flanked by letters.
    for (size_t k = i + 1; k + 1 < dot_pos; ++k) {
        if (text[k] == '.' && is_ascii_letter(static_cast<unsigned char>(text[k - 1])) &&
            is_ascii_letter(static_cast<unsigned char>(text[k + 1]))) {
            return true;
        }
    }
    return false;
}

// Returns true if `text` ends at a sentence or line boundary (ignoring trailing horizontal spaces and
// closing quotes/brackets behind '.', '!', '?').
bool ends_at_sentence_boundary(std::string_view text) noexcept {
    while (!text.empty() && is_horizontal_space(text.back()))
        text.remove_suffix(1);
    if (text.empty())
        return false;
    if (text.back() == '\n' || text.back() == '\r')
        return true;
    while (!text.empty()) {
        size_t back = text.size() - 1;
        while (back > 0 && (static_cast<unsigned char>(text[back]) & 0xc0u) == 0x80u)
            --back;
        size_t seq_len = 0;
        const uint32_t cp = decode_utf8_cp(text, back, seq_len);
        if (back + seq_len != text.size() || !is_closing_wrapper_cp(cp))
            break;
        text.remove_suffix(seq_len);
    }
    if (text.empty() || !is_sentence_terminator(text.back()))
        return false;
    if (text.back() == '.' && is_abbreviation_dot(text, text.size() - 1))
        return false;
    return true;
}

bool is_mid_clause_tail(std::string_view text) noexcept {
    while (!text.empty() && is_horizontal_space(text.back()))
        text.remove_suffix(1);
    if (text.empty())
        return false;
    const char last = text.back();
    if (last == ',' || last == ';' || last == ':' || last == '-')
        return true;
    if (text.size() >= 3) {
        const size_t at = text.size() - 3;
        size_t seq_len = 0;
        const uint32_t cp = decode_utf8_cp(text, at, seq_len);
        if (seq_len == 3 && (cp == 0x2013u || cp == 0x2014u))
            return true;
    }
    return false;
}

bool clause_trailing_punct(std::string_view clause, bool &has_comma) noexcept {
    has_comma = false;
    while (!clause.empty() && is_ascii_space(clause.back()))
        clause.remove_suffix(1);
    if (clause.empty())
        return false;
    if (clause.back() == '.' || clause.back() == '!')
        return true;
    if (clause.back() == ',') {
        has_comma = true;
        return true;
    }
    return false;
}

bool first_alpha_is_lower(std::string_view clause) noexcept {
    clause = trim_leading_horizontal_space(clause);
    if (clause.empty())
        return false;
    size_t seq_len = 0;
    const uint32_t cp = decode_utf8_cp(clause, 0, seq_len);
    return (cp >= 'a' && cp <= 'z') || cp == 0x00E4u || cp == 0x00F6u || cp == 0x00FCu || cp == 0x00DFu;
}

// Advances `pos` across the next sentence-delimited clause in `text`.
// Concatenating all clauses returned until `pos == text.size()` reproduces `text` verbatim.
std::string_view next_clause(std::string_view text, size_t &pos) noexcept {
    const size_t start = pos;
    for (size_t i = start; i < text.size();) {
        const char c = text[i];
        if (c == '\n') {
            pos = i + 1;
            return text.substr(start, pos - start);
        }
        if (is_sentence_terminator(c)) {
            if (c == '.' && is_abbreviation_dot(text, i)) {
                ++i;
                continue;
            }
            size_t end = i + 1;
            while (end < text.size()) {
                size_t seq_len = 0;
                const uint32_t cp = decode_utf8_cp(text, end, seq_len);
                if (!is_closing_wrapper_cp(cp))
                    break;
                end += seq_len;
            }
            if (end == text.size() || is_ascii_space(text[end])) {
                pos = end;
                return text.substr(start, pos - start);
            }
            ++i;
            continue;
        }
        const size_t seq_len = utf8_seq_length(text, i);
        i += seq_len > 0 ? seq_len : 1;
    }
    pos = text.size();
    return text.substr(start, pos - start);
}

// Finds the rightmost internal sentence/line boundary `pos` (0 < pos < text.size()) such that
// `text.substr(pos)` contains at least one non-whitespace character. Returns std::string_view::npos if none.
size_t find_last_internal_sentence_boundary(std::string_view text) noexcept {
    size_t best = std::string_view::npos;
    size_t pos = 0;
    while (pos < text.size()) {
        const std::string_view clause = next_clause(text, pos);
        if (pos < text.size() && ends_at_sentence_boundary(clause) && has_non_whitespace(text.substr(pos)))
            best = pos;
    }
    return best;
}

// Normalizes a candidate command phrase into a fixed stack buffer (max 32 bytes; longest command
// "letzten satz löschen" is 21 UTF-8 bytes). Folds ASCII A-Z, German NFC/NFD umlauts (ÄÖÜ -> äöü),
// and ẞ -> ß, strips at most one trailing '.', ',' or '!', and collapses internal ASCII whitespace to
// single spaces. Returns false if the candidate cannot match any command (too long or empty).
bool normalize_command_candidate(std::string_view raw, char (&out)[32], size_t &out_len) noexcept {
    std::string_view sv = trim_ascii_whitespace(raw);
    if (sv.empty())
        return false;

    // Optional single trailing '.', ',' or '!' (explicitly excludes '?' so questions never trigger).
    const char last = sv.back();
    if (last == '.' || last == ',' || last == '!')
        sv.remove_suffix(1);
    if (sv.empty())
        return false;

    out_len = 0;
    bool prev_space = false;

    const auto append_byte = [&](char b) noexcept -> bool {
        if (out_len >= sizeof(out))
            return false;
        out[out_len++] = b;
        return true;
    };

    const auto append_utf8_2 = [&](unsigned char b0, unsigned char b1) noexcept -> bool {
        if (out_len + 2 > sizeof(out))
            return false;
        out[out_len++] = static_cast<char>(b0);
        out[out_len++] = static_cast<char>(b1);
        return true;
    };

    for (size_t i = 0; i < sv.size();) {
        const unsigned char b0 = static_cast<unsigned char>(sv[i]);
        if (is_ascii_space(static_cast<char>(b0))) {
            if (!prev_space && out_len > 0) {
                if (!append_byte(' '))
                    return false;
                prev_space = true;
            }
            ++i;
            continue;
        }
        prev_space = false;

        // Check NFD German umlauts: [AaOoUu] + U+0308 (0xCC 0x88) -> NFC lowercase ä/ö/ü.
        if (i + 2 < sv.size() && static_cast<unsigned char>(sv[i + 1]) == 0xcc &&
            static_cast<unsigned char>(sv[i + 2]) == 0x88) {
            if (b0 == 'A' || b0 == 'a') {
                if (!append_utf8_2(0xc3, 0xa4))
                    return false;
                i += 3;
                continue;
            }
            if (b0 == 'O' || b0 == 'o') {
                if (!append_utf8_2(0xc3, 0xb6))
                    return false;
                i += 3;
                continue;
            }
            if (b0 == 'U' || b0 == 'u') {
                if (!append_utf8_2(0xc3, 0xbc))
                    return false;
                i += 3;
                continue;
            }
        }

        // ASCII case folding.
        if (b0 < 0x80) {
            const char folded = (b0 >= 'A' && b0 <= 'Z') ? static_cast<char>(b0 + ('a' - 'A'))
                                                         : static_cast<char>(b0);
            if (!append_byte(folded))
                return false;
            ++i;
            continue;
        }

        // German uppercase NFC umlauts: Ä (C3 84) -> ä (C3 A4), Ö (C3 96) -> ö (C3 B6), Ü (C3 9C) -> ü (C3 BC).
        if (b0 == 0xc3 && i + 1 < sv.size()) {
            const unsigned char b1 = static_cast<unsigned char>(sv[i + 1]);
            if (b1 == 0x84 || b1 == 0x96 || b1 == 0x9c) {
                if (!append_utf8_2(0xc3, static_cast<unsigned char>(b1 + 0x20)))
                    return false;
                i += 2;
                continue;
            }
        }

        // German uppercase ẞ (U+1E9E: E1 BA 9E) -> ß (U+00DF: C3 9F).
        if (b0 == 0xe1 && i + 2 < sv.size() && static_cast<unsigned char>(sv[i + 1]) == 0xba &&
            static_cast<unsigned char>(sv[i + 2]) == 0x9e) {
            if (!append_utf8_2(0xc3, 0x9f))
                return false;
            i += 3;
            continue;
        }

        // Copy valid UTF-8 sequence verbatim (e.g., already-lowercase ä/ö/ü/ß).
        const size_t seq_len = utf8_seq_length(sv, i);
        const size_t step = seq_len > 0 ? seq_len : 1;
        for (size_t k = 0; k < step; ++k) {
            if (!append_byte(sv[i + k]))
                return false;
        }
        i += step;
    }

    return out_len > 0;
}

VoiceCommandKind match_standalone_command(std::string_view clause) noexcept {
    char buf[32];
    size_t len = 0;
    if (!normalize_command_candidate(clause, buf, len))
        return VoiceCommandKind::none;

    const std::string_view norm(buf, len);
    if (norm == "new line" || norm == "neue zeile")
        return VoiceCommandKind::new_line;
    if (norm == "new paragraph" || norm == "neuer absatz")
        return VoiceCommandKind::new_paragraph;
    if (norm == "scratch that" || norm == "l\xc3\xb6sch das" || norm == "r\xc3\xbc" "ckg\xc3\xa4ngig" ||
        norm == "streich das")
        return VoiceCommandKind::scratch_that;
    if (norm == "delete last sentence" || norm == "letzten satz l\xc3\xb6schen")
        return VoiceCommandKind::undo_sentence;
    return VoiceCommandKind::none;
}

bool contains_any_command_clause(std::string_view text) noexcept {
    size_t pos = 0;
    while (pos < text.size()) {
        const std::string_view clause = next_clause(text, pos);
        if (match_standalone_command(clause) != VoiceCommandKind::none)
            return true;
    }
    return false;
}

} // namespace

UtfMetrics count_utf_metrics(std::string_view text) noexcept {
    UtfMetrics metrics{};
    for (size_t i = 0; i < text.size();) {
        const size_t n = utf8_seq_length(text, i);
        if (n == 0) {
            // Invalid byte counts as one U+FFFD replacement scalar (1 UTF-8 char, 1 UTF-16 code unit).
            ++metrics.utf8_chars;
            ++metrics.utf16_units;
            ++i;
            continue;
        }
        ++metrics.utf8_chars;
        metrics.utf16_units += (n == 4) ? 2 : 1;
        i += n;
    }
    return metrics;
}

const char *voice_command_name(VoiceCommandKind kind) noexcept {
    switch (kind) {
    case VoiceCommandKind::none:
        return "none";
    case VoiceCommandKind::new_line:
        return "new_line";
    case VoiceCommandKind::new_paragraph:
        return "new_paragraph";
    case VoiceCommandKind::scratch_that:
        return "scratch_that";
    case VoiceCommandKind::undo_sentence:
        return "undo_sentence";
    }
    return "none";
}

void VoiceCommandProcessor::reset() noexcept {
    for (auto &slot : ring_) {
        slot.text.clear();
        slot.utf8_chars = 0;
        slot.utf16_units = 0;
        slot.ends_sentence = false;
        slot.on_screen = true;
    }
    head_ = 0;
    count_ = 0;
    trim_next_prose_space_ = false;
}

void VoiceCommandProcessor::push_span(std::string text, bool on_screen) {
    if (text.empty())
        return;
    const UtfMetrics metrics = count_utf_metrics(text);
    const bool ends_sent = ends_at_sentence_boundary(text);

    size_t slot_index = 0;
    if (count_ < history_capacity) {
        slot_index = (head_ + count_) % history_capacity;
        ++count_;
    } else {
        slot_index = head_;
        head_ = (head_ + 1) % history_capacity;
    }

    CommittedSpan &slot = ring_[slot_index];
    slot.text = std::move(text);
    slot.utf8_chars = metrics.utf8_chars;
    slot.utf16_units = metrics.utf16_units;
    slot.ends_sentence = ends_sent;
    slot.on_screen = on_screen;
}

void VoiceCommandProcessor::pop_span() noexcept {
    if (count_ == 0)
        return;
    CommittedSpan &top = ring_at(count_ - 1);
    top.text.clear();
    top.utf8_chars = 0;
    top.utf16_units = 0;
    top.ends_sentence = false;
    top.on_screen = true;
    --count_;
    if (count_ == 0)
        head_ = 0;
}

void VoiceCommandProcessor::apply_scratch_that(VoiceEditAction &action) {
    if (count_ == 0)
        return;
    const auto pop_one = [&] {
        const CommittedSpan &top = ring_at(count_ - 1);
        if (top.on_screen) {
            action.erase_utf8_chars += top.utf8_chars;
            action.erase_utf16_units += top.utf16_units;
            action.erased_text.insert(0, top.text);
        } else if (action.insert_text.size() >= top.text.size()) {
            action.insert_text.resize(action.insert_text.size() - top.text.size());
        } else {
            action.insert_text.clear();
        }
        pop_span();
    };
    const bool glue_only = is_open_tail_punct_glue(ring_at(count_ - 1).text);
    pop_one();
    if (glue_only && count_ > 0 && !ring_at(count_ - 1).text.empty() && ring_at(count_ - 1).text.back() != '\n') {
        pop_one();
    }
}

void VoiceCommandProcessor::apply_undo_sentence(VoiceEditAction &action) {
    bool erased_non_ws = false;

    while (count_ > 0) {
        CommittedSpan &top = ring_at(count_ - 1);
        const size_t split = find_last_internal_sentence_boundary(top.text);
        if (split != std::string_view::npos) {
            const std::string_view tail = std::string_view(top.text).substr(split);
            const UtfMetrics tail_metrics = count_utf_metrics(tail);
            if (top.on_screen) {
                action.erase_utf8_chars += tail_metrics.utf8_chars;
                action.erase_utf16_units += tail_metrics.utf16_units;
                action.erased_text.insert(0, tail.data(), tail.size());
            } else if (action.insert_text.size() >= tail.size()) {
                action.insert_text.resize(action.insert_text.size() - tail.size());
            } else {
                action.insert_text.clear();
            }
            top.text.resize(split);
            const UtfMetrics kept_metrics = count_utf_metrics(top.text);
            top.utf8_chars = kept_metrics.utf8_chars;
            top.utf16_units = kept_metrics.utf16_units;
            top.ends_sentence = ends_at_sentence_boundary(top.text);
            return;
        }

        const bool span_has_non_ws = has_non_whitespace(top.text);
        if (top.on_screen) {
            action.erase_utf8_chars += top.utf8_chars;
            action.erase_utf16_units += top.utf16_units;
            action.erased_text.insert(0, top.text);
        } else if (action.insert_text.size() >= top.text.size()) {
            action.insert_text.resize(action.insert_text.size() - top.text.size());
        } else {
            action.insert_text.clear();
        }
        pop_span();
        erased_non_ws = erased_non_ws || span_has_non_ws;

        if (erased_non_ws && count_ > 0 && ring_at(count_ - 1).ends_sentence)
            return;
    }
}

VoiceEditAction VoiceCommandProcessor::process(std::string_view committed_text, bool enabled) {
    VoiceEditAction action{};
    if (!enabled) {
        action.insert_text.assign(committed_text.data(), committed_text.size());
        return action;
    }
    if (committed_text.empty())
        return action;

    // Fast path: zero commands in any sentence-delimited clause -> pure passthrough + history tracking.
    if (!contains_any_command_clause(committed_text)) {
        std::string_view piece = committed_text;
        if (trim_next_prose_space_) {
            const bool ring_ends_with_space =
                count_ > 0 && !ring_at(count_ - 1).text.empty() && is_ascii_space(ring_at(count_ - 1).text.back());
            if (count_ == 0 || ring_ends_with_space)
                piece = trim_leading_horizontal_space(piece);
            trim_next_prose_space_ = false;
        }
        if (!piece.empty()) {
            action.insert_text.assign(piece.data(), piece.size());
            push_span(action.insert_text, true);
        }
        return action;
    }

    bool at_span_start = true;
    size_t pos = 0;
    while (pos < committed_text.size()) {
        const std::string_view clause = next_clause(committed_text, pos);
        VoiceCommandKind cmd = match_standalone_command(clause);
        if (cmd != VoiceCommandKind::none && at_span_start && count_ > 0) {
            const CommittedSpan &prev = ring_at(count_ - 1);
            const bool leading_space = (!clause.empty() && is_horizontal_space(clause.front())) ||
                                       (!prev.text.empty() && is_horizontal_space(prev.text.back()));
            bool has_comma = false;
            const bool has_punct = clause_trailing_punct(clause, has_comma);
            const bool first_lower = first_alpha_is_lower(clause);
            if (is_mid_clause_tail(prev.text) || (leading_space && !has_punct) ||
                (!prev.ends_sentence && leading_space && first_lower && !has_comma)) {
                cmd = VoiceCommandKind::none;
            }
        }
        at_span_start = false;

        switch (cmd) {
        case VoiceCommandKind::none: {
            std::string_view piece = clause;
            if (trim_next_prose_space_) {
                const bool ring_ends_with_space =
                    count_ > 0 && !ring_at(count_ - 1).text.empty() && is_ascii_space(ring_at(count_ - 1).text.back());
                if (count_ == 0 || ring_ends_with_space)
                    piece = trim_leading_horizontal_space(piece);
                trim_next_prose_space_ = false;
            }
            if (!piece.empty()) {
                action.insert_text.append(piece.data(), piece.size());
                push_span(std::string(piece), false);
            }
            break;
        }
        case VoiceCommandKind::new_line:
            action.command = VoiceCommandKind::new_line;
            action.insert_text.push_back('\n');
            push_span("\n", false);
            trim_next_prose_space_ = true;
            break;
        case VoiceCommandKind::new_paragraph:
            action.command = VoiceCommandKind::new_paragraph;
            action.insert_text.append("\n\n", 2);
            push_span("\n\n", false);
            trim_next_prose_space_ = true;
            break;
        case VoiceCommandKind::scratch_that:
            action.command = VoiceCommandKind::scratch_that;
            apply_scratch_that(action);
            trim_next_prose_space_ = true;
            break;
        case VoiceCommandKind::undo_sentence:
            action.command = VoiceCommandKind::undo_sentence;
            apply_undo_sentence(action);
            trim_next_prose_space_ = true;
            break;
        }
    }

    // All spans retained in the ring are now represented by `action.insert_text` once applied by the caller.
    for (size_t i = 0; i < count_; ++i)
        ring_at(i).on_screen = true;

    return action;
}

} // namespace dictate
