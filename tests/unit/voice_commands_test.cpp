// Unit tests for deterministic bilingual (EN + DE) voice editing & undo with UTF-8/UTF-16 parity verification.
#include "core/utf8.hpp"
#include "core/voice_commands.hpp"

#include <cstdio>
#include <string>
#include <string_view>
#include <vector>

using namespace dictate;

namespace {

int failures = 0;

void fail(const char *what, const std::string &detail) {
    std::fprintf(stderr, "FAIL %s: %s\n", what, detail.c_str());
    ++failures;
}

void expect_true(bool cond, const char *what) {
    if (!cond)
        fail(what, "expected true, got false");
}

void expect_eq(size_t got, size_t want, const char *what) {
    if (got != want)
        fail(what, "got " + std::to_string(got) + ", want " + std::to_string(want));
}

void expect_eq(const std::string &got, const std::string &want, const char *what) {
    if (got != want)
        fail(what, "got \"" + got + "\", want \"" + want + "\"");
}

void expect_eq(VoiceCommandKind got, VoiceCommandKind want, const char *what) {
    if (got != want) {
        fail(what, std::string("got ") + voice_command_name(got) + ", want " + voice_command_name(want));
    }
}

void expect_eq(UtfMetrics got, UtfMetrics want, const char *what) {
    if (got != want) {
        fail(what, "got (u8=" + std::to_string(got.utf8_chars) + ", u16=" + std::to_string(got.utf16_units) +
                       "), want (u8=" + std::to_string(want.utf8_chars) + ", u16=" + std::to_string(want.utf16_units) +
                       ")");
    }
}

// Reference UTF-8 <-> UTF-16 converter for end-to-end macOS (CGEvent Backspace / scalar) vs
// iOS (UITextDocumentProxy::deleteBackward / UTF-16 code unit) parity simulation.
std::u16string utf8_to_utf16(std::string_view utf8) {
    std::u16string out;
    for (size_t i = 0; i < utf8.size();) {
        const auto b0 = static_cast<unsigned char>(utf8[i]);
        uint32_t cp = 0xfffd;
        size_t step = 1;
        if (b0 < 0x80) {
            cp = b0;
            step = 1;
        } else if (b0 >= 0xc2 && b0 < 0xe0 && i + 1 < utf8.size()) {
            const auto b1 = static_cast<unsigned char>(utf8[i + 1]);
            cp = ((b0 & 0x1fu) << 6) | (b1 & 0x3fu);
            step = 2;
        } else if (b0 >= 0xe0 && b0 < 0xf0 && i + 2 < utf8.size()) {
            const auto b1 = static_cast<unsigned char>(utf8[i + 1]);
            const auto b2 = static_cast<unsigned char>(utf8[i + 2]);
            cp = ((b0 & 0x0fu) << 12) | ((b1 & 0x3fu) << 6) | (b2 & 0x3fu);
            step = 3;
        } else if (b0 >= 0xf0 && b0 < 0xf5 && i + 3 < utf8.size()) {
            const auto b1 = static_cast<unsigned char>(utf8[i + 1]);
            const auto b2 = static_cast<unsigned char>(utf8[i + 2]);
            const auto b3 = static_cast<unsigned char>(utf8[i + 3]);
            cp = ((b0 & 0x07u) << 18) | ((b1 & 0x3fu) << 12) | ((b2 & 0x3fu) << 6) | (b3 & 0x3fu);
            step = 4;
        }
        if (cp <= 0xffffu) {
            out.push_back(static_cast<char16_t>(cp));
        } else {
            const uint32_t adj = cp - 0x10000u;
            out.push_back(static_cast<char16_t>(0xd800u + (adj >> 10)));
            out.push_back(static_cast<char16_t>(0xdc00u + (adj & 0x3ffu)));
        }
        i += step;
    }
    return out;
}

void pop_back_utf8_codepoints(std::string &buf, size_t count) {
    for (size_t n = 0; n < count && !buf.empty(); ++n) {
        while (!buf.empty() && (static_cast<unsigned char>(buf.back()) & 0xc0u) == 0x80u)
            buf.pop_back();
        if (!buf.empty())
            buf.pop_back();
    }
}

struct SimulatedDocument {
    std::string utf8_buf;
    std::u16string utf16_buf;

    void apply(const VoiceEditAction &action, const char *step_label) {
        // Verify erased_text matches exact UTF-8/UTF-16 metrics and is the exact suffix of the on-screen document.
        expect_eq(count_utf_metrics(action.erased_text), UtfMetrics{action.erase_utf8_chars, action.erase_utf16_units},
                  step_label);
        if (action.erased_text.size() > utf8_buf.size() ||
            std::string_view(utf8_buf).substr(utf8_buf.size() - action.erased_text.size()) != action.erased_text) {
            fail(step_label, "erased_text did not match exact suffix of on-screen UTF-8 document");
        }
        // Erase on macOS (UTF-8 codepoints) and iOS (UTF-16 code units) independently.
        pop_back_utf8_codepoints(utf8_buf, action.erase_utf8_chars);
        if (action.erase_utf16_units <= utf16_buf.size()) {
            utf16_buf.resize(utf16_buf.size() - action.erase_utf16_units);
        } else {
            fail(step_label, "erase_utf16_units exceeded document length");
            utf16_buf.clear();
        }
        utf8_buf += action.insert_text;
        utf16_buf += utf8_to_utf16(action.insert_text);

        // Invariant: both platforms must remain 100% identical after every edit!
        const std::u16string expected_u16 = utf8_to_utf16(utf8_buf);
        if (utf16_buf != expected_u16) {
            fail(step_label, "UTF-8 and UTF-16 document buffers diverged (u16 len=" +
                                 std::to_string(utf16_buf.size()) + ", want=" + std::to_string(expected_u16.size()) +
                                 ")");
        }
    }
};

void test_utf_metrics() {
    expect_eq(count_utf_metrics(""), UtfMetrics{0, 0}, "metrics: empty");
    expect_eq(count_utf_metrics("Hello!"), UtfMetrics{6, 6}, "metrics: ASCII");
    // German umlauts + sharp s: 4 x 2-byte UTF-8 = 8 bytes, 4 scalar chars, 4 UTF-16 units.
    expect_eq(count_utf_metrics("\xc3\xa4\xc3\xb6\xc3\xbc\xc3\x9f"), UtfMetrics{4, 4}, "metrics: German äöüß");
    // Uppercase German + Euro (3-byte BMP): ÄÖÜ€ -> 4 chars, 4 UTF-16 units.
    expect_eq(count_utf_metrics("\xc3\x84\xc3\x96\xc3\x9c\xe2\x82\xac"), UtfMetrics{4, 4}, "metrics: ÄÖÜ€");
    // 4-byte emoji surrogate pairs: "Hi 😀🚀!" -> 6 codepoints, 8 UTF-16 code units.
    expect_eq(count_utf_metrics("Hi \xf0\x9f\x98\x80\xf0\x9f\x9a\x80!"), UtfMetrics{6, 8},
              "metrics: ASCII + 4-byte emoji surrogate pairs");
    // Mixed German + 3-byte BMP + 4-byte emoji: "Öl ✨ 🇩🇪" (flag = 2 regional indicators, each 4-byte).
    expect_eq(count_utf_metrics("\xc3\x96l \xe2\x9c\xa8 \xf0\x9f\x87\xa9\xf0\x9f\x87\xaa"), UtfMetrics{7, 9},
              "metrics: German + BMP sparkle + flag surrogate pair");
    // Malformed / truncated / overlong UTF-8 must not UB and counts each bad byte as 1 replacement scalar.
    const std::string bad_bytes = std::string("A") + "\xff\xfe" + "\xc0\xaf" + "\xf0\x9f" + "Z";
    expect_eq(count_utf_metrics(bad_bytes), UtfMetrics{8, 8}, "metrics: malformed UTF-8 bytes");
}

void test_disabled_passthrough() {
    VoiceCommandProcessor proc;
    const auto a1 = proc.process("Hello world.", false);
    expect_eq(a1.erase_utf8_chars, 0, "disabled: prose erase u8");
    expect_eq(a1.erase_utf16_units, 0, "disabled: prose erase u16");
    expect_eq(a1.insert_text, "Hello world.", "disabled: prose text");
    expect_eq(a1.command, VoiceCommandKind::none, "disabled: prose cmd");
    expect_eq(proc.history_size(), 0, "disabled: tracks nothing");

    const auto a2 = proc.process("New line.", false);
    expect_eq(a2.insert_text, "New line.", "disabled: new line passthrough");
    expect_eq(a2.command, VoiceCommandKind::none, "disabled: new line cmd none");

    const auto a3 = proc.process("Scratch that.", false);
    expect_eq(a3.erase_utf8_chars, 0, "disabled: scratch that erase 0");
    expect_eq(a3.insert_text, "Scratch that.", "disabled: scratch that passthrough");
    expect_eq(a3.command, VoiceCommandKind::none, "disabled: scratch that cmd none");
    expect_eq(proc.history_size(), 0, "disabled: history still 0");

    // Existing history is preserved untouched when a subsequent call has enabled == false.
    (void)proc.process("Tracked.", true);
    expect_eq(proc.history_size(), 1, "enabled: history is 1");
    const auto a4 = proc.process("Scratch that.", false);
    expect_eq(a4.insert_text, "Scratch that.", "disabled after enabled: passthrough");
    expect_eq(proc.history_size(), 1, "disabled after enabled: history untouched");
}

void test_bilingual_formatting_commands() {
    const std::vector<std::string> new_line_phrases = {
        "new line",      "New line.",     "NEW LINE!",     "new line,",
        "  New Line.  ", " neue zeile",   "Neue Zeile.",   "NEUE ZEILE!",
        "Neue zeile,",   "new   line.",
    };
    for (const auto &phrase : new_line_phrases) {
        VoiceCommandProcessor proc;
        const auto act = proc.process(phrase, true);
        expect_eq(act.erase_utf8_chars, 0, "new_line erase u8");
        expect_eq(act.erase_utf16_units, 0, "new_line erase u16");
        expect_eq(act.insert_text, "\n", "new_line insert");
        expect_eq(act.command, VoiceCommandKind::new_line, "new_line kind");
    }

    const std::vector<std::string> new_para_phrases = {
        "new paragraph",     "New Paragraph.",  "NEW PARAGRAPH!",   " new paragraph,",
        "neuer absatz",      "Neuer Absatz.",   "NEUER ABSATZ!",    "Neuer absatz,",
        "  NEUER  ABSATZ. ",
    };
    for (const auto &phrase : new_para_phrases) {
        VoiceCommandProcessor proc;
        const auto act = proc.process(phrase, true);
        expect_eq(act.erase_utf8_chars, 0, "new_paragraph erase u8");
        expect_eq(act.erase_utf16_units, 0, "new_paragraph erase u16");
        expect_eq(act.insert_text, "\n\n", "new_paragraph insert");
        expect_eq(act.command, VoiceCommandKind::new_paragraph, "new_paragraph kind");
    }
}

void test_bilingual_scratch_that_and_utf_parity() {
    // Test all English + German aliases, including uppercase umlauts and macOS NFD decomposed umlauts.
    const std::vector<std::string> scratch_phrases = {
        "scratch that",
        "Scratch that.",
        "SCRATCH THAT!",
        " scratch that,",
        "l\xc3\xb6sch das",                      // lösch das
        "L\xc3\xb6sch das.",                     // Lösch das.
        "L\xc3\x96SCH DAS!",                     // LÖSCH DAS!
        "Lo\xcc\x88sch das.",                    // NFD Lösch das.
        "r\xc3\xbc" "ckg\xc3\xa4ngig",           // rückgängig
        "R\xc3\xbc" "ckg\xc3\xa4ngig.",          // Rückgängig.
        "R\xc3\x9c" "CKG\xc3\x84NGIG!",          // RÜCKGÄNGIG!
        "Ru\xcc\x88" "ckga\xcc\x88ngig,",        // NFD Rückgängig,
        "streich das",
        "Streich das.",
        "STREICH DAS!",
    };

    for (const auto &cmd : scratch_phrases) {
        VoiceCommandProcessor proc;
        SimulatedDocument doc;
        // "Grüße 🚀" -> G(1,1) r(1,1) ü(1,1) ß(1,1) e(1,1) ' '(1,1) 🚀(1,2) = (7 u8, 8 u16)
        const std::string span = "Gr\xc3\xbc\xc3\x9f" "e \xf0\x9f\x9a\x80";
        doc.apply(proc.process(span, true), "scratch setup");
        const auto act = proc.process(cmd, true);
        expect_eq(act.command, VoiceCommandKind::scratch_that, "scratch alias kind");
        expect_eq(act.erase_utf8_chars, 7, "scratch alias erase u8");
        expect_eq(act.erase_utf16_units, 8, "scratch alias erase u16");
        expect_eq(act.insert_text, "", "scratch alias insert empty");
        doc.apply(act, "scratch apply");
        expect_eq(doc.utf8_buf, "", "scratch alias document empty");
        expect_eq(proc.history_size(), 0, "scratch alias popped ring");
    }

    // Sequential pops including formatting spans + empty-ring no-op.
    VoiceCommandProcessor proc;
    SimulatedDocument doc;
    doc.apply(proc.process("Hallo Welt.", true), "seq 1");
    doc.apply(proc.process(" Neue Zeile.", true), "seq 2");
    doc.apply(proc.process("Tsch\xc3\xbcss \xf0\x9f\x98\x80!", true), "seq 3");
    expect_eq(doc.utf8_buf, "Hallo Welt.\nTsch\xc3\xbcss \xf0\x9f\x98\x80!", "seq doc before undo");

    // Undo "Tschüss 😀!" (10 u8 chars, 11 u16 units).
    const auto u1 = proc.process(" L\xc3\xb6sch das.", true);
    expect_eq(u1.erase_utf8_chars, 10, "seq undo 1 u8");
    expect_eq(u1.erase_utf16_units, 11, "seq undo 1 u16");
    doc.apply(u1, "seq undo 1");
    expect_eq(doc.utf8_buf, "Hallo Welt.\n", "seq doc after undo 1");

    // Undo "\n" (1 u8, 1 u16).
    const auto u2 = proc.process("R\xc3\xbc" "ckg\xc3\xa4ngig!", true);
    expect_eq(u2.erase_utf8_chars, 1, "seq undo 2 u8");
    expect_eq(u2.erase_utf16_units, 1, "seq undo 2 u16");
    doc.apply(u2, "seq undo 2");
    expect_eq(doc.utf8_buf, "Hallo Welt.", "seq doc after undo 2");

    // Undo "Hallo Welt." (11 u8, 11 u16).
    const auto u3 = proc.process("Scratch that.", true);
    expect_eq(u3.erase_utf8_chars, 11, "seq undo 3 u8");
    expect_eq(u3.erase_utf16_units, 11, "seq undo 3 u16");
    doc.apply(u3, "seq undo 3");
    expect_eq(doc.utf8_buf, "", "seq doc after undo 3");

    // Undo on empty ring is a safe no-op.
    const auto u4 = proc.process("Scratch that.", true);
    expect_eq(u4.command, VoiceCommandKind::scratch_that, "empty undo kind");
    expect_eq(u4.erase_utf8_chars, 0, "empty undo u8");
    expect_eq(u4.erase_utf16_units, 0, "empty undo u16");
    expect_eq(u4.insert_text, "", "empty undo insert");
}

void test_undo_sentence_scenarios() {
    // 1. Multi-span streaming sentence + open_tail punctuation glue.
    {
        VoiceCommandProcessor proc;
        SimulatedDocument doc;
        doc.apply(proc.process("First sentence.", true), "ms 1");
        doc.apply(proc.process(" The quick", true), "ms 2");
        doc.apply(proc.process(" brown \xf0\x9f\xa6\x8a", true), "ms 3"); // fox emoji (4-byte)
        doc.apply(proc.process(".", true), "ms 4");                        // open_tail glue

        const auto act = proc.process(" Delete last sentence.", true);
        expect_eq(act.command, VoiceCommandKind::undo_sentence, "ms kind");
        // Erased: " The quick" (10,10) + " brown 🦊" (8,9) + "." (1,1) = (19 u8, 20 u16).
        expect_eq(act.erase_utf8_chars, 19, "ms erase u8");
        expect_eq(act.erase_utf16_units, 20, "ms erase u16");
        doc.apply(act, "ms apply");
        expect_eq(doc.utf8_buf, "First sentence.", "ms doc after undo");
        expect_eq(proc.history_size(), 1, "ms ring leaves first sentence");
    }

    // 2. German command variants (NFC, uppercase, NFD) + intra-span multi-sentence trimming.
    {
        VoiceCommandProcessor proc;
        SimulatedDocument doc;
        doc.apply(proc.process("Erster Satz. Zweiter Satz mit \xc3\x84pfeln \xf0\x9f\x8d\x8e! Dritter Satz.", true),
                  "de intra setup");

        // Delete " Dritter Satz." (14, 14) via lowercase German.
        const auto d1 = proc.process("letzten satz l\xc3\xb6schen", true);
        expect_eq(d1.command, VoiceCommandKind::undo_sentence, "de intra 1 kind");
        expect_eq(d1.erase_utf8_chars, 14, "de intra 1 u8");
        expect_eq(d1.erase_utf16_units, 14, "de intra 1 u16");
        doc.apply(d1, "de intra 1");
        expect_eq(doc.utf8_buf, "Erster Satz. Zweiter Satz mit \xc3\x84pfeln \xf0\x9f\x8d\x8e!", "de intra 1 doc");

        // Delete " Zweiter Satz mit Äpfeln 🍎!" (27 u8, 28 u16) via ALL-CAPS German.
        const auto d2 = proc.process("LETZTEN SATZ L\xc3\x96SCHEN!", true);
        expect_eq(d2.command, VoiceCommandKind::undo_sentence, "de intra 2 kind");
        expect_eq(d2.erase_utf8_chars, 27, "de intra 2 u8");
        expect_eq(d2.erase_utf16_units, 28, "de intra 2 u16");
        doc.apply(d2, "de intra 2");
        expect_eq(doc.utf8_buf, "Erster Satz.", "de intra 2 doc");

        // Delete "Erster Satz." (12, 12) via NFD German.
        const auto d3 = proc.process("Letzten Satz lo\xcc\x88schen.", true);
        expect_eq(d3.command, VoiceCommandKind::undo_sentence, "de intra 3 kind");
        expect_eq(d3.erase_utf8_chars, 12, "de intra 3 u8");
        expect_eq(d3.erase_utf16_units, 12, "de intra 3 u16");
        doc.apply(d3, "de intra 3");
        expect_eq(doc.utf8_buf, "", "de intra 3 doc");
        expect_eq(proc.history_size(), 0, "de intra 3 ring empty");
    }

    // 3. Newline acts as a sentence boundary when erasing a subsequent sentence.
    {
        VoiceCommandProcessor proc;
        SimulatedDocument doc;
        doc.apply(proc.process("Line one.", true), "nl 1");
        doc.apply(proc.process("New line.", true), "nl 2");
        doc.apply(proc.process("Line two in progress", true), "nl 3");
        const auto act = proc.process("Delete last sentence.", true);
        expect_eq(act.erase_utf8_chars, 20, "nl undo u8");
        expect_eq(act.erase_utf16_units, 20, "nl undo u16");
        doc.apply(act, "nl undo");
        expect_eq(doc.utf8_buf, "Line one.\n", "nl doc keeps newline");
    }

    // 4. Mixed intra-span + cross-span sentence + decimal number does not split sentence.
    {
        VoiceCommandProcessor proc;
        SimulatedDocument doc;
        doc.apply(proc.process("Keep this. Price is 3.50", true), "mix 1");
        doc.apply(proc.process(" dollars.", true), "mix 2");
        const auto act = proc.process("Delete last sentence.", true);
        // Should erase " Price is 3.50 dollars." (23, 23), NOT stop at "3.".
        expect_eq(act.erase_utf8_chars, 23, "mix decimal u8");
        expect_eq(act.erase_utf16_units, 23, "mix decimal u16");
        doc.apply(act, "mix decimal apply");
        expect_eq(doc.utf8_buf, "Keep this.", "mix decimal doc");
    }
}

void test_strict_false_positive_guard() {
    const std::vector<std::string> prose_samples = {
        "don't scratch that itch",
        "Don't scratch that itch.",
        "draw a new line on the chart",
        "Draw a new line on the chart.",
        "I want a new line.",
        "Please add a new paragraph here.",
        "We should scratch that idea.",
        "Never delete last sentence without asking.",
        "Das ist eine neue Zeile.",
        "Wir brauchen einen neuen Absatz.",
        "Bitte mach das r\xc3\xbc" "ckg\xc3\xa4ngig.",
        "Du kannst den letzten Satz l\xc3\xb6schen.",
        "Er sagte l\xc3\xb6sch das nicht.",
        "Streich das Wort einfach durch.",
        "Wait, scratch that.",
        "Yes, new line.",
        "New line, new price.",
        "New line?",
        "Scratch that?",
        "L\xc3\xb6sch das?",
        "\"New line.\"",
        "(Scratch that)",
        "new line..",
        "new-line",
        "e.g. new line",
        "z.B. neue Zeile",
        "Undo",
    };

    for (const auto &prose : prose_samples) {
        VoiceCommandProcessor proc;
        (void)proc.process("Prior context.", true);
        const auto act = proc.process(prose, true);
        expect_eq(act.command, VoiceCommandKind::none, ("false-positive cmd: " + prose).c_str());
        expect_eq(act.erase_utf8_chars, 0, ("false-positive erase u8: " + prose).c_str());
        expect_eq(act.erase_utf16_units, 0, ("false-positive erase u16: " + prose).c_str());
        expect_eq(act.insert_text, prose, ("false-positive text verbatim: " + prose).c_str());
    }
}

void test_sentence_delimited_multi_clause() {
    // 1. Prose followed by cleanly sentence-delimited formatting command.
    {
        VoiceCommandProcessor proc;
        SimulatedDocument doc;
        const auto a1 = proc.process("Hello world. New line.", true);
        expect_eq(a1.command, VoiceCommandKind::new_line, "clause trailing new_line cmd");
        expect_eq(a1.erase_utf8_chars, 0, "clause trailing new_line erase");
        expect_eq(a1.insert_text, "Hello world.\n", "clause trailing new_line text");
        doc.apply(a1, "clause trailing new_line");

        const auto a2 = proc.process("Guten Tag! Neuer Absatz.", true);
        expect_eq(a2.command, VoiceCommandKind::new_paragraph, "clause trailing new_para cmd");
        expect_eq(a2.insert_text, "Guten Tag!\n\n", "clause trailing new_para text");
        doc.apply(a2, "clause trailing new_para");
        expect_eq(doc.utf8_buf, "Hello world.\nGuten Tag!\n\n", "clause trailing doc");
    }

    // 2. Prose cancelled by scratch_that in the SAME committed chunk -> 0 backspaces emitted!
    {
        VoiceCommandProcessor proc;
        SimulatedDocument doc;
        doc.apply(proc.process("Keep me.", true), "same-chunk setup");
        const auto act = proc.process(" Wrong words. Scratch that.", true);
        expect_eq(act.command, VoiceCommandKind::scratch_that, "same-chunk cancel cmd");
        expect_eq(act.erase_utf8_chars, 0, "same-chunk cancel erase u8");
        expect_eq(act.erase_utf16_units, 0, "same-chunk cancel erase u16");
        expect_eq(act.insert_text, "", "same-chunk cancel insert empty");
        doc.apply(act, "same-chunk cancel apply");
        expect_eq(doc.utf8_buf, "Keep me.", "same-chunk cancel doc unchanged");
    }

    // 3. Double scratch_that in same chunk: cancels uncommitted prefix AND erases prior on-screen span!
    {
        VoiceCommandProcessor proc;
        SimulatedDocument doc;
        doc.apply(proc.process("Old \xf0\x9f\x98\x80.", true), "double-scratch setup"); // 6 u8, 7 u16
        const auto act = proc.process(" Temp. Scratch that. Scratch that.", true);
        expect_eq(act.command, VoiceCommandKind::scratch_that, "double-scratch cmd");
        expect_eq(act.erase_utf8_chars, 6, "double-scratch erase u8");
        expect_eq(act.erase_utf16_units, 7, "double-scratch erase u16");
        expect_eq(act.insert_text, "", "double-scratch insert empty");
        doc.apply(act, "double-scratch apply");
        expect_eq(doc.utf8_buf, "", "double-scratch doc empty");
    }

    // 4. Leading undo + replacement in the same chunk.
    {
        VoiceCommandProcessor proc;
        SimulatedDocument doc;
        doc.apply(proc.process("Meet at four.", true), "replace-1 setup");
        const auto act = proc.process("Scratch that. Meet at five.", true);
        expect_eq(act.command, VoiceCommandKind::scratch_that, "replace-1 cmd");
        expect_eq(act.erase_utf8_chars, 13, "replace-1 erase u8");
        expect_eq(act.erase_utf16_units, 13, "replace-1 erase u16");
        expect_eq(act.insert_text, "Meet at five.", "replace-1 insert trimmed at doc start");
        doc.apply(act, "replace-1 apply");
        expect_eq(doc.utf8_buf, "Meet at five.", "replace-1 doc");
    }

    // 5. Leading undo + replacement after an existing first sentence keeps single space.
    {
        VoiceCommandProcessor proc;
        SimulatedDocument doc;
        doc.apply(proc.process("First.", true), "replace-2 setup 1");
        doc.apply(proc.process(" Wrong.", true), "replace-2 setup 2");
        const auto act = proc.process("Scratch that. Right.", true);
        expect_eq(act.erase_utf8_chars, 7, "replace-2 erase u8");
        expect_eq(act.insert_text, " Right.", "replace-2 keeps separating space");
        doc.apply(act, "replace-2 apply");
        expect_eq(doc.utf8_buf, "First. Right.", "replace-2 doc");
    }

    // 6. Leading formatting command + next sentence strips leading space after newline.
    {
        VoiceCommandProcessor proc;
        SimulatedDocument doc;
        doc.apply(proc.process("Line one.", true), "lead-nl setup");
        const auto act = proc.process(" New line. Line two.", true);
        expect_eq(act.command, VoiceCommandKind::new_line, "lead-nl cmd");
        expect_eq(act.insert_text, "\nLine two.", "lead-nl text");
        doc.apply(act, "lead-nl apply");
        expect_eq(doc.utf8_buf, "Line one.\nLine two.", "lead-nl doc");
    }

    // 7. LiveStream open_tail glued period followed by command (formatting vs scratch_that).
    {
        VoiceCommandProcessor proc;
        SimulatedDocument doc;
        doc.apply(proc.process("Hello", true), "open-tail 1");
        const auto act = proc.process(". New line.", true);
        expect_eq(act.command, VoiceCommandKind::new_line, "open-tail cmd");
        expect_eq(act.insert_text, ".\n", "open-tail text");
        doc.apply(act, "open-tail apply");
        expect_eq(doc.utf8_buf, "Hello.\n", "open-tail doc");
    }
    {
        // 300-899 ms pause: LiveStream committed "Wrong 🇵🇾" and held "." in open_tail, then emitted ". Scratch that."
        VoiceCommandProcessor proc;
        SimulatedDocument doc;
        doc.apply(proc.process("Wrong \xf0\x9f\x87\xb5\xf0\x9f\x87\xbe", true), "open-tail scratch 1");
        const auto act = proc.process(". Scratch that. Right.", true);
        expect_eq(act.command, VoiceCommandKind::scratch_that, "open-tail scratch same-chunk cmd");
        expect_eq(act.erased_text, "Wrong \xf0\x9f\x87\xb5\xf0\x9f\x87\xbe",
                  "open-tail scratch same-chunk erases word span and cancels uncommitted period");
        expect_eq(act.insert_text, "Right.", "open-tail scratch same-chunk replacement");
        doc.apply(act, "open-tail scratch same-chunk apply");
        expect_eq(doc.utf8_buf, "Right.", "open-tail scratch same-chunk doc");
    }
    {
        // >= 900 ms utterance_pause: LiveStream emitted "Wrong 🇵🇾" then "." on screen, followed by "Scratch that."
        VoiceCommandProcessor proc;
        SimulatedDocument doc;
        doc.apply(proc.process("Wrong \xf0\x9f\x87\xb5\xf0\x9f\x87\xbe", true), "open-tail settled 1");
        doc.apply(proc.process(".", true), "open-tail settled 2");
        const auto act = proc.process("Scratch that.", true);
        expect_eq(act.command, VoiceCommandKind::scratch_that, "open-tail settled cmd");
        expect_eq(act.erased_text, "Wrong \xf0\x9f\x87\xb5\xf0\x9f\x87\xbe.",
                  "open-tail settled erases both glued period and word span");
        doc.apply(act, "open-tail settled apply");
        expect_eq(doc.utf8_buf, "", "open-tail settled doc empty");
    }
}

void test_fixed_ring_overflow_and_reset() {
    VoiceCommandProcessor proc;
    SimulatedDocument doc;

    // Push 24 spans of distinct lengths so eviction order is unmistakably verified.
    std::vector<size_t> pushed_lens;
    for (size_t i = 0; i < 24; ++i) {
        std::string span = "S" + std::to_string(i) + std::string(i % 5 + 1, 'x') + ".";
        pushed_lens.push_back(span.size());
        doc.apply(proc.process(span, true), "ring push");
    }
    expect_eq(proc.history_size(), VoiceCommandProcessor::history_capacity, "ring capped at 16");
    expect_eq(VoiceCommandProcessor::history_capacity, 16, "ring capacity constant is 16");

    // Pop all 16 retained spans (indices 23 down to 8).
    for (size_t k = 0; k < 16; ++k) {
        const size_t idx = 23 - k;
        const auto act = proc.process("scratch that", true);
        expect_eq(act.erase_utf8_chars, pushed_lens[idx], "ring pop exact length u8");
        expect_eq(act.erase_utf16_units, pushed_lens[idx], "ring pop exact length u16");
        doc.apply(act, "ring pop apply");
    }
    expect_eq(proc.history_size(), 0, "ring empty after 16 pops");

    // 17th pop must erase 0 (oldest 8 spans were bounded-evicted).
    const auto extra = proc.process("scratch that", true);
    expect_eq(extra.erase_utf8_chars, 0, "ring 17th pop u8 is 0");
    expect_eq(extra.erase_utf16_units, 0, "ring 17th pop u16 is 0");

    // Verify reset().
    (void)proc.process("Alpha.", true);
    (void)proc.process("Beta.", true);
    expect_eq(proc.history_size(), 2, "pre-reset history size");
    proc.reset();
    expect_eq(proc.history_size(), 0, "post-reset history size");
    const auto after_reset = proc.process("Scratch that.", true);
    expect_eq(after_reset.erase_utf8_chars, 0, "post-reset scratch erase 0");
}

void test_command_names_and_empty_input() {
    expect_eq(std::string(voice_command_name(VoiceCommandKind::none)), "none", "name none");
    expect_eq(std::string(voice_command_name(VoiceCommandKind::new_line)), "new_line", "name new_line");
    expect_eq(std::string(voice_command_name(VoiceCommandKind::new_paragraph)), "new_paragraph", "name new_paragraph");
    expect_eq(std::string(voice_command_name(VoiceCommandKind::scratch_that)), "scratch_that", "name scratch_that");
    expect_eq(std::string(voice_command_name(VoiceCommandKind::undo_sentence)), "undo_sentence", "name undo_sentence");

    VoiceCommandProcessor proc;
    const auto empty_act = proc.process("", true);
    expect_true(empty_act == VoiceEditAction{0, 0, "", VoiceCommandKind::none, ""}, "empty input action");
    expect_eq(proc.history_size(), 0, "empty input does not push to ring");

    // Multi-codepoint grapheme clusters (ZWJ family + Regional Indicator flag + skin-tone modifier) and multi-clause
    // scratch + mid-insert + undo_sentence preserve exact chronological erased_text for macOS Backspace cluster counting.
    {
        VoiceCommandProcessor gp;
        SimulatedDocument doc;
        const std::string grapheme_span =
            "Hi \xf0\x9f\x91\xa8\xe2\x80\x8d\xf0\x9f\x91\xa9\xe2\x80\x8d\xf0\x9f\x91\xa7\xe2\x80\x8d\xf0\x9f\x91\xa6 "
            "\xf0\x9f\x87\xb5\xf0\x9f\x87\xbe \xf0\x9f\x91\x8d\xf0\x9f\x8f\xbd!";
        doc.apply(gp.process(grapheme_span, true), "grapheme push");
        const auto act = gp.process("Scratch that.", true);
        expect_eq(act.erased_text, grapheme_span, "grapheme scratch_that preserves exact UTF-8 erased_text");
        doc.apply(act, "grapheme undo");
        expect_eq(doc.utf8_buf, "", "grapheme doc cleared");

        doc.apply(gp.process("Hello", true), "stack 1");
        doc.apply(gp.process(" world", true), "stack 2");
        const auto stack_act = gp.process("Scratch that. Mid \xf0\x9f\x87\xb5\xf0\x9f\x87\xbe. Delete last sentence.", true);
        expect_eq(stack_act.erased_text, "Hello world", "interleaved scratch + uncommitted insert + undo_sentence");
        expect_eq(stack_act.insert_text, "", "interleaved uncommitted insert cancelled cleanly");
        doc.apply(stack_act, "stack undo");
        expect_eq(doc.utf8_buf, "", "stack doc cleared");
    }
}

void test_partition_invariance_and_unicode_wrappers() {
    // P0.3 T1: Partitioning normal prose containing command substrings must not trigger destructive commands.
    {
        VoiceCommandProcessor p;
        SimulatedDocument doc;
        const auto a1 = p.process("Don't", true);
        const auto a2 = p.process(" scratch that", true);
        const auto a3 = p.process(" itch.", true);
        expect_eq(a2.erase_utf8_chars, 0, "P0.3 T1: mid-prose ' scratch that' does not erase 'Don't'");
        expect_eq(a2.command, VoiceCommandKind::none, "P0.3 T1: command stays none");
        doc.apply(a1, "T1 1");
        doc.apply(a2, "T1 2");
        doc.apply(a3, "T1 3");
        expect_eq(doc.utf8_buf, "Don't scratch that itch.", "P0.3 T1: rendered document equals unsplit prose");
    }

    // Partition invariance across multi-chunk prose splits of documented false-positive sentences.
    const std::vector<std::vector<std::string>> partitioned_prose = {
        {"Don't", " scratch that", " itch."},
        {"Don't ", "scratch that", " itch."},
        {"Don't", " scratch that."},
        {"We should", " scratch that", " idea."},
        {"Never", " delete last sentence", " without asking."},
        {"Bitte mach das", " r\xc3\xbc" "ckg\xc3\xa4ngig."},
        {"Du kannst den", " letzten Satz l\xc3\xb6schen."},
        {"Er sagte", " l\xc3\xb6sch das", " nicht."},
        {"I want a", " new line."},
        {"Das ist eine", " neue Zeile."},
        {"Wait,", " scratch that."},
        {"Yes,", " new line."},
        {"e.g.", " new line"},
        {"z.B.", " neue Zeile"},
        {"Prior context.", " Streich das", " Wort einfach durch."},
    };
    for (const auto &chunks : partitioned_prose) {
        std::string whole;
        for (const auto &c : chunks)
            whole += c;
        VoiceCommandProcessor single_proc, split_proc;
        SimulatedDocument single_doc, split_doc;
        single_doc.apply(single_proc.process(whole, true), "partition whole");
        for (const auto &c : chunks) {
            const auto act = split_proc.process(c, true);
            expect_eq(act.command, VoiceCommandKind::none, ("partition cmd none: " + whole).c_str());
            expect_eq(act.erase_utf8_chars, 0, ("partition erase 0: " + whole).c_str());
            split_doc.apply(act, "partition chunk");
        }
        expect_eq(split_doc.utf8_buf, single_doc.utf8_buf, ("partition invariance: " + whole).c_str());
    }

    // P0.4 T2: Unicode typographic closing quotes/wrappers after .!? terminate sentences properly.
    {
        VoiceCommandProcessor proc;
        SimulatedDocument doc;
        doc.apply(proc.process("Er sagte: \xE2\x80\x9EJa.\xE2\x80\x9C Weiter.", true), "T2 setup");
        const auto act = proc.process("Delete last sentence.", true);
        expect_eq(act.command, VoiceCommandKind::undo_sentence, "P0.4 T2: command");
        expect_eq(act.erase_utf8_chars, 8, "P0.4 T2: erases only ' Weiter.' (8 scalars)");
        expect_eq(act.erase_utf16_units, 8, "P0.4 T2: erases 8 UTF-16 units");
        doc.apply(act, "T2 apply");
        expect_eq(doc.utf8_buf, "Er sagte: \xE2\x80\x9EJa.\xE2\x80\x9C", "P0.4 T2: preserves quoted sentence");

        // Second undo erases the remaining quoted sentence cleanly.
        const auto act2 = proc.process("Delete last sentence.", true);
        expect_eq(act2.erase_utf8_chars, 15, "P0.4 T2: second undo erases entire remaining sentence");
        doc.apply(act2, "T2 apply 2");
        expect_eq(doc.utf8_buf, "", "P0.4 T2: empty after second undo");
    }
    for (const std::string &wrapper : {"\xE2\x80\x9D", "\xE2\x80\x99", "\xC2\xBB", "\xC2\xAB", "\xE2\x80\xBA",
                                       "\xE2\x80\xB9"}) {
        VoiceCommandProcessor proc;
        SimulatedDocument doc;
        const std::string first = "First." + wrapper;
        doc.apply(proc.process(first + " Tail.", true), "wrapper setup");
        const auto act = proc.process("Delete last sentence.", true);
        expect_eq(act.erase_utf8_chars, 6, "P0.4 wrapper: erases only ' Tail.'");
        doc.apply(act, "wrapper apply");
        expect_eq(doc.utf8_buf, first, "P0.4 wrapper: retains first sentence with wrapper");
    }
}

void test_cross_span_prose_space_trim() {
    // Flow 1: "New line." followed in the NEXT process() call by " World." trims leading space on fast path.
    {
        VoiceCommandProcessor proc;
        SimulatedDocument doc;
        doc.apply(proc.process("Hello.", true), "cross-nl 1");
        doc.apply(proc.process(" New line.", true), "cross-nl 2");
        const auto a3 = proc.process(" World.", true);
        expect_eq(a3.command, VoiceCommandKind::none, "cross-nl 3 cmd none");
        expect_eq(a3.insert_text, "World.", "cross-nl 3 trims leading space across span boundary");
        doc.apply(a3, "cross-nl 3");
        expect_eq(doc.utf8_buf, "Hello.\nWorld.", "cross-nl rendered doc");
    }

    // "New paragraph." followed in the next process() call by " World.".
    {
        VoiceCommandProcessor proc;
        SimulatedDocument doc;
        doc.apply(proc.process("Hello.", true), "cross-np 1");
        doc.apply(proc.process(" New paragraph.", true), "cross-np 2");
        const auto a3 = proc.process(" World.", true);
        expect_eq(a3.insert_text, "World.", "cross-np 3 trims leading space across span boundary");
        doc.apply(a3, "cross-np 3");
        expect_eq(doc.utf8_buf, "Hello.\n\nWorld.", "cross-np rendered doc");
    }

    // "Scratch that." emptying the document -> next span trims leading space; when prior sentence remains, keeps space.
    {
        VoiceCommandProcessor proc;
        SimulatedDocument doc;
        doc.apply(proc.process("Wrong.", true), "cross-st-empty 1");
        doc.apply(proc.process(" Scratch that.", true), "cross-st-empty 2");
        const auto a3 = proc.process(" Right.", true);
        expect_eq(a3.insert_text, "Right.", "cross-st emptying ring trims leading space");
        doc.apply(a3, "cross-st-empty 3");
        expect_eq(doc.utf8_buf, "Right.", "cross-st-empty rendered doc");
    }
    {
        VoiceCommandProcessor proc;
        SimulatedDocument doc;
        doc.apply(proc.process("First.", true), "cross-st-keep 1");
        doc.apply(proc.process(" Wrong.", true), "cross-st-keep 2");
        doc.apply(proc.process(" Scratch that.", true), "cross-st-keep 3");
        const auto a4 = proc.process(" Right.", true);
        expect_eq(a4.insert_text, " Right.", "cross-st with prior sentence keeps separating space");
        doc.apply(a4, "cross-st-keep 4");
        expect_eq(doc.utf8_buf, "First. Right.", "cross-st-keep rendered doc");
    }

    // reset() clears pending trim_next_prose_space_ state.
    {
        VoiceCommandProcessor proc;
        (void)proc.process("Hello.", true);
        (void)proc.process(" New line.", true);
        proc.reset();
        const auto after_reset = proc.process(" World.", true);
        expect_eq(after_reset.insert_text, " World.", "reset clears cross-span trim flag");
    }
}

} // namespace

void test_decode_utf8_last_bounded() {
    size_t n = 99;
    expect_eq(decode_utf8_last("", n), 0xFFFDu, "empty decode_utf8_last cp");
    expect_eq(n, 0, "empty decode_utf8_last len");

    expect_eq(decode_utf8_last("Hello!", n), uint32_t('!'), "1-byte ASCII tail");
    expect_eq(n, 1, "1-byte len");

    expect_eq(decode_utf8_last("Hi\xC2\xBB", n), 0x00BBu, "2-byte guillemet tail");
    expect_eq(n, 2, "2-byte len");

    expect_eq(decode_utf8_last("Hi\xE2\x80\x94", n), 0x2014u, "3-byte em-dash tail");
    expect_eq(n, 3, "3-byte len");

    expect_eq(decode_utf8_last("Hi\xF0\x9F\xA6\x8A", n), 0x1F98Au, "4-byte emoji tail");
    expect_eq(n, 4, "4-byte len");

    // Valid 2-byte scalar followed by 1 orphan continuation byte must report only the 1 malformed trailing byte.
    expect_eq(decode_utf8_last("Hi\xC2\xBB\x80", n), 0xFFFDu, "orphan continuation behind valid scalar");
    expect_eq(n, 1, "orphan continuation step is 1");

    // Pathological 64 KiB continuation-byte run decodes in O(1) and preserves VoiceCommandProcessor stability.
    const std::string malformed_run = "Hello." + std::string(65536, '\x80');
    expect_eq(decode_utf8_last(malformed_run, n), 0xFFFDu, "64 KiB continuation run returns U+FFFD");
    expect_eq(n, 1, "64 KiB continuation run step is 1");

    VoiceCommandProcessor proc;
    const auto act = proc.process(malformed_run, true);
    expect_eq(act.command, VoiceCommandKind::none, "malformed run passthrough");
    expect_eq(act.insert_text.size(), malformed_run.size(), "malformed run preserved");
    const auto undo = proc.process("Scratch that.", true);
    expect_eq(undo.erase_utf8_chars, 6 + 65536, "malformed run scratch utf8 count");
    expect_eq(undo.erase_utf16_units, 6 + 65536, "malformed run scratch utf16 count");
}

int main() {
    test_decode_utf8_last_bounded();
    test_utf_metrics();
    test_disabled_passthrough();
    test_bilingual_formatting_commands();
    test_bilingual_scratch_that_and_utf_parity();
    test_undo_sentence_scenarios();
    test_strict_false_positive_guard();
    test_sentence_delimited_multi_clause();
    test_fixed_ring_overflow_and_reset();
    test_command_names_and_empty_input();
    test_partition_invariance_and_unicode_wrappers();
    test_cross_span_prose_space_trim();

    if (failures != 0) {
        std::fprintf(stderr, "FAILED %d checks\n", failures);
        return 1;
    }
    std::printf("PASS voice_commands_test (all bilingual, UTF-8/UTF-16 parity, false-positive & ring checks)\n");
    return 0;
}
