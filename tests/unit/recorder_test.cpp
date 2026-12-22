// Checks Recorder (RT ingestion, overflow accounting, state transitions, wait_for()), WakeSignal (including
// time_point::max() clamp), HotkeyFilter (swallow tracking, overlapping holds, tap-disabled reset, synthetic
// passthrough), and doctor Accessibility status formatting. Without arguments it needs no audio device;
// "recorder-test --device" also records 300 ms from the default input.
#include "platform/audio_file.hpp"
#include "platform/macos.hpp"
#include "platform/recorder.hpp"

#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <filesystem>
#include <fstream>
#include <limits>
#include <thread>
#include <unistd.h>
#include <vector>

using namespace dictate;
using std::chrono::milliseconds;

namespace {
int failures = 0;

void check(bool cond, const char *what) {
    if (cond)
        return;
    std::fprintf(stderr, "FAIL %s\n", what);
    ++failures;
}

double ms_from(Clock::time_point t) { return std::chrono::duration<double, std::milli>(Clock::now() - t).count(); }

void test_wake_signal_max_deadline() {
    WakeSignal wake;
    int published_payload = 0; // non-atomic: proves WakeSignal::signal() -> wait_until() happens-before under TSan
    std::thread waker([&] {
        std::this_thread::sleep_for(milliseconds(20));
        published_payload = 0x2026;
        wake.signal();
    });
    const auto t = Clock::now();
    // Must clamp deadline - now before nanosecond conversion so time_point::max() never causes EINTR/EINVAL.
    const bool signalled = wake.wait_until(Clock::time_point::max());
    const int observed_payload = signalled ? published_payload : 0;
    waker.join();
    check(signalled, "WakeSignal::wait_until(time_point::max()) waits and wakes cleanly on signal");
    check(observed_payload == 0x2026, "WakeSignal::signal() establishes release-acquire happens-before with wait_until");
    check(ms_from(t) < 2000.0, "WakeSignal::wait_until(time_point::max()) woke promptly");
}

void test_recorder_rt_ingest_and_overflow() {
    Recorder r;
    check(r.capture_state() == Recorder::CaptureState::stopped, "new Recorder starts stopped");
    check(r.dropped_samples() == 0, "new Recorder has 0 dropped samples");
    check(r.recovery_count() == 0, "new Recorder has 0 recoveries");

    // Ingest multi-chunk PCM16 (> 512 samples) directly through the DICTATE_NONBLOCKING kernel.
    std::vector<int16_t> tone(2048);
    for (size_t i = 0; i < tone.size(); ++i)
        tone[i] = static_cast<int16_t>(16384.0 * std::sin(2.0 * M_PI * 440.0 * double(i) / double(sample_rate)));
    const auto res = r.ingest_pcm16(tone.data(), tone.size());
    check(res.kept == tone.size(), "ingest_pcm16 keeps all 2048 samples across 4 chunks");
    check(res.sum_sq > 0.0 && std::isfinite(res.sum_sq), "ingest_pcm16 computes positive finite energy");
    check(r.peak() > 0.1f && r.peak() <= 1.0f, "ingest_pcm16 updates peak within (0.1, 1.0]");
    check(r.dropped_samples() == 0, "no overflow below ring capacity");
    const auto slice = r.slice_from(0);
    check(slice.samples.size() == tone.size() && slice.end == tone.size(),
          "slice_from drains all ingested samples into SampleWindow");

    // Overflow across multiple chunks (> SpscSampleRing::capacity = 65536): dropped_samples() must count EVERY
    // dropped sample across all chunks, not stop early at the first overflowing chunk.
    const size_t overflow_len = SpscSampleRing::capacity + 1500;
    std::vector<int16_t> big(overflow_len, 4096);
    const auto ov = r.ingest_pcm16(big.data(), big.size());
    check(ov.kept == SpscSampleRing::capacity, "overflow keeps exactly ring capacity samples");
    check(r.dropped_samples() == 1500, "overflow accounts for all 1500 dropped samples across remaining chunks");

    // Idle freeze/abort are safe no-ops; concurrent abort()/finish_stop() with non-empty ring/window always serialize
    // cleanly without data races and leave CaptureState::stopped.
    const auto frozen_idle = r.freeze_slice_from(0);
    check(frozen_idle.samples.empty() && frozen_idle.end == 0, "freeze_slice_from on stopped recorder returns empty");
    r.abort();
    check(r.capture_state() == Recorder::CaptureState::stopped, "abort on stopped recorder remains stopped");
    std::atomic<bool> stop_seeding{false};
    std::thread seeder([&] {
        std::vector<int16_t> chunk(256, 1024);
        while (!stop_seeding.load(std::memory_order_acquire)) {
            (void)r.ingest_pcm16(chunk.data(), chunk.size());
        }
    });
    std::thread t1([&] {
        for (int i = 0; i < 64; ++i)
            r.abort();
    });
    std::thread t2([&] {
        for (int i = 0; i < 64; ++i)
            r.finish_stop();
    });
    t1.join();
    t2.join();
    stop_seeding.store(true, std::memory_order_release);
    seeder.join();
    r.abort();
    check(r.capture_state() == Recorder::CaptureState::stopped && r.slice_from(0).samples.empty(),
          "concurrent abort/finish_stop with active producer leave recorder stopped and clean");
}

void test_recorder_f32_headroom_and_nonfinite_safety() {
    // 1. Sub-80 Hz plosive (+6 dBFS @ 10 Hz) + +0.8 DC offset superimposed with -12 dBFS (0.25) 440 Hz speech:
    //    raw input peaks at +2.65 (> 1.0 full-scale). Float32 capture removes the low-frequency energy via the 80 Hz
    //    Butterworth HighPassFilter BEFORE [-1, 1] clamping, whereas pre-quantized PCM16 hard-clips the speech wave.
    constexpr size_t N = 4096; // 256 ms @ 16 kHz
    std::vector<float> raw_f32(N);
    std::vector<int16_t> clipped_pcm16(N);
    std::vector<float> clean_speech(N);
    for (size_t i = 0; i < N; ++i) {
        const double t = double(i) / double(sample_rate);
        const double speech = 0.25 * std::sin(2.0 * M_PI * 440.0 * t);
        const double plosive_and_dc = 0.80 + 1.60 * std::sin(2.0 * M_PI * 10.0 * t);
        const double mixed = speech + plosive_and_dc;
        raw_f32[i] = static_cast<float>(mixed);
        clean_speech[i] = static_cast<float>(speech);
        const double clamped = mixed < -1.0 ? -1.0 : (mixed > (32767.0 / 32768.0) ? (32767.0 / 32768.0) : mixed);
        clipped_pcm16[i] = static_cast<int16_t>(std::lrint(clamped * 32768.0));
    }

    Recorder rec_f32, rec_pcm, rec_ref;
    const auto res_f32 = rec_f32.ingest_f32(raw_f32.data(), raw_f32.size());
    (void)rec_pcm.ingest_pcm16(clipped_pcm16.data(), clipped_pcm16.size());
    (void)rec_ref.ingest_f32(clean_speech.data(), clean_speech.size());
    check(res_f32.kept == N && std::isfinite(res_f32.sum_sq) && res_f32.sum_sq > 0.0,
          "ingest_f32 keeps all 4096 samples with finite energy");

    const auto out_f32 = rec_f32.slice_from(0).samples;
    const auto out_pcm = rec_pcm.slice_from(0).samples;
    const auto out_ref = rec_ref.slice_from(0).samples;
    float max_err_f32 = 0.f;
    float max_err_pcm = 0.f;
    float steady_peak_f32 = 0.f;
    // Measure after 150 ms (2400 samples) once the 80 Hz HPF transient on the DC/10 Hz step settles.
    for (size_t i = 2400; i < N; ++i) {
        max_err_f32 = std::max(max_err_f32, std::fabs(out_f32[i] - out_ref[i]));
        max_err_pcm = std::max(max_err_pcm, std::fabs(out_pcm[i] - out_ref[i]));
        steady_peak_f32 = std::max(steady_peak_f32, std::fabs(out_f32[i]));
    }
    check(max_err_f32 < 0.06f && steady_peak_f32 < 0.35f,
          "Float32 pre-HPF headroom recovers unclipped 440 Hz speech under +8.5 dBFS plosive + DC offset");
    check(max_err_pcm > 0.20f, "PCM16 pre-HPF quantization clips under the same +8.5 dBFS plosive + DC offset");

    // 2. Non-finite (NaN, +-Inf) and extreme virtual-driver surge must never poison HighPassFilter IIR state (z1_, z2_).
    Recorder rec_nan;
    std::vector<float> dirty(2048);
    dirty[0] = std::numeric_limits<float>::quiet_NaN();
    dirty[1] = std::numeric_limits<float>::infinity();
    dirty[2] = -std::numeric_limits<float>::infinity();
    dirty[3] = 1.0e20f;
    dirty[4] = -1.0e20f;
    for (size_t i = 5; i < dirty.size(); ++i) {
        dirty[i] = static_cast<float>(0.25 * std::sin(2.0 * M_PI * 440.0 * double(i) / double(sample_rate)));
    }
    const auto dirty_res = rec_nan.ingest_f32(dirty.data(), dirty.size());
    check(dirty_res.kept == dirty.size() && std::isfinite(dirty_res.sum_sq),
          "ingest_f32 sum_sq stays finite across NaN/Inf/1e20 spikes");
    const auto dirty_out = rec_nan.slice_from(0).samples;
    bool all_valid = dirty_out.size() == dirty.size();
    float tail_energy = 0.f;
    for (size_t i = 0; i < dirty_out.size(); ++i) {
        if (!std::isfinite(dirty_out[i]) || dirty_out[i] < -1.0f || dirty_out[i] > 1.0f)
            all_valid = false;
        if (i >= 1500)
            tail_energy += dirty_out[i] * dirty_out[i];
    }
    check(all_valid, "ingest_f32 sanitizes NaN/Inf/1e20 spikes without poisoning biquad IIR state");
    check(tail_energy > 5.0f, "biquad recovers clean 440 Hz speech immediately after non-finite/1e20 transient");
}

void test_recorder_level_callback_atomicity() {
    static_assert(alignof(Recorder) >= 128, "Recorder must align producer/consumer cache lines to 128 B");
    Recorder r;
    static std::atomic<int> tag_a{1};
    static std::atomic<int> tag_b{2};
    static std::atomic<size_t> torn_count{0};
    static std::atomic<size_t> null_ctx_count{0};
    static std::atomic<size_t> invocations{0};
    torn_count.store(0, std::memory_order_relaxed);
    null_ctx_count.store(0, std::memory_order_relaxed);
    invocations.store(0, std::memory_order_relaxed);

    const auto cb_a = +[](void *ctx, float) noexcept DICTATE_NONBLOCKING {
        invocations.fetch_add(1, std::memory_order_relaxed);
        if (!ctx)
            null_ctx_count.fetch_add(1, std::memory_order_relaxed);
        else if (ctx != static_cast<void *>(&tag_a))
            torn_count.fetch_add(1, std::memory_order_relaxed);
    };
    const auto cb_b = +[](void *ctx, float) noexcept DICTATE_NONBLOCKING {
        invocations.fetch_add(1, std::memory_order_relaxed);
        if (!ctx)
            null_ctx_count.fetch_add(1, std::memory_order_relaxed);
        else if (ctx != static_cast<void *>(&tag_b))
            torn_count.fetch_add(1, std::memory_order_relaxed);
    };

    std::atomic<bool> done{false};
    std::thread reader([&] {
        while (!done.load(std::memory_order_acquire)) {
            r.dispatch_level(0.5f);
        }
    });
    for (int i = 0; i < 200000; ++i) {
        r.set_level_callback(cb_a, &tag_a);
        r.clear_level_callback();
        r.set_level_callback(cb_b, &tag_b);
        r.clear_level_callback();
    }
    done.store(true, std::memory_order_release);
    reader.join();
    r.clear_level_callback();
    if (null_ctx_count.load() > 0 || torn_count.load() > 0) {
        std::fprintf(stderr, "level callback race observed: null_ctx=%zu torn=%zu invocations=%zu\n",
                     null_ctx_count.load(), torn_count.load(), invocations.load());
    }
    check(null_ctx_count.load() == 0, "level callback never invoked with null ctx during concurrent clear");
    check(torn_count.load() == 0, "level callback never invoked with mismatched ctx during concurrent swap");
}

void test_hotkey_filter() {
    using Kind = HotkeyFilter::EventKind;
    using Act = HotkeyFilter::Action;
    constexpr uint64_t kCtrlCmd = uint64_t(kCGEventFlagMaskControl | kCGEventFlagMaskCommand);
    constexpr uint64_t kCaps = uint64_t(kCGEventFlagMaskAlphaShift);
    constexpr uint64_t kShift = uint64_t(kCGEventFlagMaskShift);

    HotkeyFilter f;

    // 1. Bare F18 toggles, autorepeat is swallowed, matching keyUp is swallowed once.
    check(f.evaluate(Kind::key_down, HotkeyFilter::kKeyF18, 0, false, 0) == Act::swallow_toggle,
          "bare F18 triggers toggle");
    check(f.evaluate(Kind::key_down, HotkeyFilter::kKeyF18, 0, true, 0) == Act::swallow,
          "held F18 autorepeat is swallowed");
    check(f.evaluate(Kind::key_up, HotkeyFilter::kKeyF18, 0, false, 0) == Act::swallow,
          "matching F18 keyUp is swallowed");
    check(f.evaluate(Kind::key_up, HotkeyFilter::kKeyF18, 0, false, 0) == Act::pass_through,
          "stray F18 keyUp passes through");

    // 2. Ctrl+Cmd+D works with CapsLock on, but rejects extra Shift.
    check(f.evaluate(Kind::key_down, HotkeyFilter::kKeyD, kCtrlCmd | kShift, false, 0) == Act::pass_through,
          "Ctrl+Cmd+Shift+D does not trigger toggle");
    check(f.evaluate(Kind::key_down, HotkeyFilter::kKeyD, kCtrlCmd | kCaps, false, 0) == Act::swallow_toggle,
          "Ctrl+Cmd+D with CapsLock triggers toggle");

    // 3. Overlapping Escape while D is still held must NOT clobber D's swallowed keyUp.
    check(f.evaluate(Kind::key_down, HotkeyFilter::kKeyEscape, 0, false, 0) == Act::maybe_cancel,
          "bare Escape offers cancel");
    f.mark_swallowed(HotkeyFilter::kKeyEscape);
    check(f.evaluate(Kind::key_up, HotkeyFilter::kKeyD, 0, false, 0) == Act::swallow,
          "overlapping D keyUp is still swallowed after Escape");
    check(f.evaluate(Kind::key_up, HotkeyFilter::kKeyEscape, 0, false, 0) == Act::swallow,
          "overlapping Escape keyUp is independently swallowed");
    check(f.swallowed_mask() == 0, "all swallowed bits cleared after both keyUps");

    // 4. Unaccepted Escape (when not recording) never swallows its keyUp.
    check(f.evaluate(Kind::key_down, HotkeyFilter::kKeyEscape, 0, false, 0) == Act::maybe_cancel,
          "unaccepted Escape returns maybe_cancel");
    check(f.evaluate(Kind::key_up, HotkeyFilter::kKeyEscape, 0, false, 0) == Act::pass_through,
          "unaccepted Escape keyUp passes through");

    // 5. Tap-disabled timeout clears all swallowed keys and requests re-enable.
    check(f.evaluate(Kind::key_down, HotkeyFilter::kKeyF18, 0, false, 0) == Act::swallow_toggle,
          "F18 down before timeout");
    check(f.evaluate(Kind::tap_disabled, 0, 0, false, 0) == Act::reenable_tap,
          "tap_disabled returns reenable_tap");
    check(f.swallowed_mask() == 0, "tap_disabled clears swallowed mask");
    check(f.evaluate(Kind::key_up, HotkeyFilter::kKeyF18, 0, false, 0) == Act::pass_through,
          "F18 keyUp after tap_disabled passes through");

    // 6. Synthetic events tagged with kCarbonSig always pass through.
    check(f.evaluate(Kind::key_down, HotkeyFilter::kKeyF18, 0, false, int64_t(HotkeyFilter::kCarbonSig)) ==
              Act::pass_through,
          "synthetic F18 passes through");
    check(f.evaluate(Kind::key_down, HotkeyFilter::kKeyD, kCtrlCmd, false, int64_t(HotkeyFilter::kCarbonSig)) ==
              Act::pass_through,
          "synthetic Ctrl+Cmd+D passes through");
    check(f.evaluate(Kind::key_down, HotkeyFilter::kKeyEscape, 0, false, int64_t(HotkeyFilter::kCarbonSig)) ==
              Act::pass_through,
          "synthetic Escape passes through");
}

void test_composed_character_backspace_counts() {
    check(count_composed_characters("") == 0, "empty string has 0 composed characters");
    check(count_composed_characters("Hello!") == 6, "ASCII characters count 1:1");
    check(count_composed_characters("Line 1\n\nLine 2") == 14, "double LF counts as 2 Return backspaces");
    check(count_composed_characters("A\r\nB") == 3, "CRLF counts as 1 composed newline matching type_text()");

    // NFC vs NFD combining marks: macOS Backspace deletes the composed grapheme (base + combining accent) in 1 press.
    check(count_composed_characters("Gr\xc3\xbc\xc3\x9f" "e") == 5, "NFC Grüße = 5 composed characters");
    check(count_composed_characters("Gru\xcc\x88\xc3\x9f" "e") == 5, "NFD Gru+U+0308+ße = 5 composed characters");
    check(count_composed_characters("Asuncio\xcc\x81n") == 8, "NFD Asunción = 8 composed characters");

    // Emoji: surrogate pair (1), skin-tone modifier (1), Regional Indicator flags (1 per flag), ZWJ family (1), keycap (1).
    check(count_composed_characters("Hi \xf0\x9f\x9a\x80") == 4, "Hi + rocket emoji = 4 Backspaces");
    check(count_composed_characters("\xf0\x9f\x91\x8d\xf0\x9f\x8f\xbd") == 1,
          "thumbs-up + medium skin tone = 1 Backspace (2 scalars, 4 UTF-16 units)");
    check(count_composed_characters("\xf0\x9f\x87\xb5\xf0\x9f\x87\xbe") == 1,
          "Paraguay flag (2 regional indicators) = 1 Backspace");
    check(count_composed_characters("\xf0\x9f\x87\xb5\xf0\x9f\x87\xbe\xf0\x9f\x87\xa9\xf0\x9f\x87\xaa") == 2,
          "two adjacent flags (PY + DE) = 2 Backspaces");
    check(count_composed_characters(
              "\xf0\x9f\x91\xa8\xe2\x80\x8d\xf0\x9f\x91\xa9\xe2\x80\x8d\xf0\x9f\x91\xa7\xe2\x80\x8d\xf0\x9f\x91\xa6") == 1,
          "4-person ZWJ family emoji = 1 Backspace (7 scalars, 11 UTF-16 units)");
    check(count_composed_characters("1\xef\xb8\x8f\xe2\x83\xa3") == 1,
          "keycap 1 (digit + VS16 + combining enclosing keycap) = 1 Backspace");

    // Malformed UTF-8 bytes are stripped by well_formed() in type_text(), so Backspace count matches typed characters.
    const std::string malformed = std::string("A") + "\xff\xfe" + "Z";
    check(count_composed_characters(malformed) == 2, "malformed UTF-8 fallback matches well_formed() typed characters");
}

void test_ax_text_surface_injection_and_fallbacks() {
    struct MockEditor {
        std::u16string buf;
        CFRange sel{0, 0};
        bool ignore_set_text = false;  // Chromium/Electron silent no-op bug
        bool ignore_set_range = false; // Read-only selection bug
        bool fail_set_text = false;    // kAXErrorCannotComplete / timeout

        AxTextSurface make_surface(std::string role = "AXTextArea", std::string exe = "notes") {
            AxTextSurface s;
            s.executable_name = std::move(exe);
            s.role = std::move(role);
            s.selected_text_settable = true;
            s.selected_range_settable = true;
            s.get_selected_range = [this]() -> std::optional<CFRange> { return sel; };
            s.set_selected_range = [this](CFRange r) -> bool {
                if (r.location < 0 || r.length < 0 || size_t(r.location + r.length) > buf.size())
                    return false;
                if (!ignore_set_range)
                    sel = r;
                return true;
            };
            s.read_utf16_range = [this](CFRange r) -> std::optional<std::u16string> {
                if (r.location < 0 || r.length < 0 || size_t(r.location + r.length) > buf.size())
                    return std::nullopt;
                return buf.substr(size_t(r.location), size_t(r.length));
            };
            s.set_selected_text = [this](std::u16string_view ins) -> bool {
                if (fail_set_text)
                    return false;
                if (ignore_set_text)
                    return true; // returns kAXErrorSuccess without mutating!
                buf.replace(size_t(sel.location), size_t(sel.length), ins.data(), ins.size());
                sel = CFRangeMake(sel.location + CFIndex(ins.size()), 0);
                return true;
            };
            return s;
        }
    };

    // 1. Atomic insertion + grapheme-exact erase+replace with ZWJ family emoji + Paraguay & Germany flags + NFD accent.
    {
        MockEditor ed;
        auto s = ed.make_surface("AXTextArea", "textedit");
        const std::string prefix = "Hola Asuncio\xcc\x81n: ";
        const std::string wrong =
            "Wrong \xf0\x9f\x91\xa8\xe2\x80\x8d\xf0\x9f\x91\xa9\xe2\x80\x8d\xf0\x9f\x91\xa7\xe2\x80\x8d\xf0\x9f\x91\xa6 "
            "\xf0\x9f\x87\xb5\xf0\x9f\x87\xbe\xf0\x9f\x87\xa9\xf0\x9f\x87\xaa.";
        check(count_composed_characters(wrong) == 11, "wrong suffix has 11 composed clusters");
        check(try_ax_edit_surface(s, 0, prefix + wrong), "AX inserts complex Unicode text into AXTextArea");
        check(try_ax_edit_surface(s, 11, "Right!\r\nNext line."),
              "AX atomically erases 11 composed clusters (27 UTF-16 units) and inserts CRLF-normalized replacement");

        CFStringRef res_cf =
            CFStringCreateWithCharacters(nullptr, reinterpret_cast<const UniChar *>(ed.buf.data()), CFIndex(ed.buf.size()));
        char utf8_out[256]{};
        const bool ok_u8 = res_cf && CFStringGetCString(res_cf, utf8_out, sizeof(utf8_out), kCFStringEncodingUTF8);
        if (res_cf)
            CFRelease(res_cf);
        check(ok_u8 && std::string(utf8_out) == prefix + "Right!\nNext line.",
              "AX atomic erase+replace leaves exact expected UTF-8 document with normalized LF");
    }

    // 2. Chromium / Electron silent no-op bug (SetSelectedText returns kAXErrorSuccess without moving caret):
    //    must return false AND roll back any expanded selection so CGEvent fallback runs cleanly with 0 corruption.
    {
        MockEditor ed;
        auto s = ed.make_surface("AXTextArea", "code");
        check(try_ax_edit_surface(s, 0, "Keep me"), "seed buffer before Chromium no-op simulation");
        const CFRange orig_caret = ed.sel;
        ed.ignore_set_text = true;
        check(!try_ax_edit_surface(s, 0, "dropped?"),
              "Chromium silent no-op on insert is detected via unchanged caret and triggers CGEvent fallback");
        check(!try_ax_edit_surface(s, 4, "replacement"),
              "Chromium silent no-op on erase+replace is detected and triggers CGEvent fallback");
        check(ed.sel.location == orig_caret.location && ed.sel.length == 0,
              "expanded selection is rolled back to original collapsed caret when AX SetSelectedText silently no-ops");
    }

    // 3. Partial failure on SetSelectedText (e.g. 50 ms IPC timeout) rolls back expanded selection.
    {
        MockEditor ed;
        auto s = ed.make_surface("AXTextArea", "safari");
        check(try_ax_edit_surface(s, 0, "Hello world"), "seed Safari textarea");
        const CFRange orig_caret = ed.sel;
        ed.fail_set_text = true;
        check(!try_ax_edit_surface(s, 5, ""), "failed AX pure erase returns false for CGEvent fallback");
        check(ed.sel.location == orig_caret.location && ed.sel.length == 0,
              "failed AX pure erase restores original collapsed caret");
    }

    // 4. Terminal PTY denylist, Secure Event Input, password subrole, and single-line AXTextField newline guard.
    {
        MockEditor ed;
        for (const char *term : {"terminal", "iterm2", "ghostty", "alacritty", "kitty", "wezterm-gui", "warp"}) {
            auto s = ed.make_surface("AXTextArea", term);
            check(!try_ax_edit_surface(s, 0, "ls -la"), "terminal PTY bypasses AXSelectedText for CGEvent keystrokes");
        }
        auto sec = ed.make_surface("AXTextField", "loginwindow");
        sec.secure_input = true;
        check(!try_ax_edit_surface(sec, 0, "secret"), "Secure Event Input bypasses AX");

        auto pw = ed.make_surface("AXTextField", "safari");
        pw.subrole = "AXSecureTextField";
        check(!try_ax_edit_surface(pw, 0, "secret"), "AXSecureTextField subrole bypasses AX");

        auto single = ed.make_surface("AXTextField", "spotlight");
        check(try_ax_edit_surface(single, 0, "inline query"), "plain prose uses AX on single-line AXTextField");
        check(!try_ax_edit_surface(single, 0, "\n"),
              "newline on single-line AXTextField falls back to CGEvent key_return");

        // Block-editor paragraph node boundary (caret at location 0 or fewer clusters than erase_clusters):
        // falls back to CGEvent Backspace so kVK_Delete crosses into the previous paragraph block cleanly.
        MockEditor block_ed;
        auto block = block_ed.make_surface("AXTextArea", "notion");
        check(!try_ax_edit_surface(block, 1, ""),
              "erase at location 0 in child paragraph node falls back to CGEvent kVK_Delete");
        check(try_ax_edit_surface(block, 0, "Hi"), "seed 2 chars in child block");
        check(!try_ax_edit_surface(block, 3, ""),
              "erase exceeding local AX node prefix falls back to CGEvent kVK_Delete without mutating");
        check(block_ed.buf.size() == 2 && block_ed.sel.location == 2 && block_ed.sel.length == 0,
              "fallback leaves child AX node untouched before CGEvent runs");
    }
}

void test_accessibility_status_report() {
    const std::string bin = "/opt/homebrew/Cellar/ane-dictate/0.10.0/bin/ane-dictate";
    auto fmt = [&](bool trusted, const std::optional<std::string> &daemon_status) {
        DoctorAccessibilityContext ctx{};
        ctx.process_trusted = trusted;
        ctx.daemon_status = daemon_status;
        ctx.cli_binary_path = bin;
        return format_doctor_accessibility_status(ctx);
    };
    const auto s1 = fmt(true, std::string("OK idle"));
    check(s1.find("trusted") != std::string::npos && s1.find("not trusted") == std::string::npos,
          "daemon trusted + shell trusted reports trusted");

    const auto s2 = fmt(false, std::string("OK idle"));
    check(s2.find("trusted for running daemon") != std::string::npos,
          "daemon trusted + untrusted shell reports running daemon as trusted");

    const auto s3 = fmt(true, std::string("OK idle (waiting for Accessibility)"));
    check(s3.find("daemon not trusted") != std::string::npos && s3.find(bin) != std::string::npos,
          "untrusted daemon + trusted shell clearly flags daemon as not trusted");

    const auto s4 = fmt(false, std::string("OK recording (waiting for Accessibility)"));
    check(s4.find("daemon not trusted") != std::string::npos,
          "untrusted daemon + untrusted shell flags daemon as not trusted");

    const auto s5 = fmt(true, std::nullopt);
    check(s5.find("daemon not running") != std::string::npos, "offline + trusted shell notes daemon not running");

    const auto s6 = fmt(false, std::nullopt);
    check(s6.find("not trusted") != std::string::npos && s6.find(bin) != std::string::npos,
          "offline + untrusted shell reports not trusted with binary path");

    // 7. Live process_executable_path(getpid()) + SecStaticCode inspection on our own test Mach-O binary.
    const std::string self_exe = executable_path();
    const std::string pid_exe = process_executable_path(getpid());
    check(!self_exe.empty() && pid_exe == self_exe,
          "process_executable_path(getpid()) matches resolved executable_path()");
    check(process_executable_path(-1).empty(), "process_executable_path(-1) returns empty cleanly");

    const BinaryCodeSignInfo self_cs = inspect_code_signature(self_exe);
    check(self_cs.valid && !self_cs.identifier.empty() && self_cs.cdhash.size() == 16,
          "inspect_code_signature reads valid Mach-O signature, identifier, and 16-hex CDHash prefix");
    check(!inspect_code_signature("/nonexistent/ane-dictate-missing-bin").valid,
          "inspect_code_signature returns valid=false on missing binary");

    // 8. CLI-vs-daemon binary mismatch + ad-hoc TCC drift + deleted-after-upgrade diagnostics.
    DoctorAccessibilityContext mismatch_ctx{};
    mismatch_ctx.process_trusted = false;
    mismatch_ctx.daemon_status = std::string("OK idle (waiting for Accessibility)");
    mismatch_ctx.cli_binary_path = "/tmp/ane-dictate-build/ane-dictate";
    mismatch_ctx.daemon_binary_path = "/opt/homebrew/Cellar/ane-dictate/0.10.2/bin/ane-dictate";
    mismatch_ctx.daemon_binary_on_disk = true;
    mismatch_ctx.target_codesign.valid = true;
    mismatch_ctx.target_codesign.adhoc = true;
    mismatch_ctx.target_codesign.identifier = "ane-dictate";
    mismatch_ctx.target_codesign.cdhash = "0123456789abcdef";
    const std::string s_mismatch = format_doctor_accessibility_status(mismatch_ctx);
    check(s_mismatch.find("allow /opt/homebrew/Cellar/ane-dictate/0.10.2/bin/ane-dictate") != std::string::npos &&
              s_mismatch.find("differs from CLI /tmp/ane-dictate-build/ane-dictate") != std::string::npos &&
              s_mismatch.find("ad-hoc signature resets TCC") != std::string::npos,
          "untrusted mismatched daemon names the running daemon binary (not CLI) and flags ad-hoc TCC drift");

    mismatch_ctx.daemon_binary_on_disk = false;
    const std::string s_unlinked = format_doctor_accessibility_status(mismatch_ctx);
    check(s_unlinked.find("no longer exists on disk after upgrade") != std::string::npos,
          "unlinked Cellar daemon binary instructs operator to restart daemon");

    BinaryCodeSignInfo persistent_cs{};
    persistent_cs.valid = true;
    persistent_cs.adhoc = false;
    persistent_cs.identifier = "io.github.avion23.ane-dictate";
    persistent_cs.authority = "ane-dictate Local Signer";
    persistent_cs.cdhash = "fedcba9876543210";
    const std::string cs_line = format_codesign_status(persistent_cs, mismatch_ctx.target_codesign);
    check(cs_line.find("ane-dictate Local Signer") != std::string::npos &&
              cs_line.find("id=io.github.avion23.ane-dictate") != std::string::npos &&
              cs_line.find("[CLI binary is ad-hoc") != std::string::npos,
          "format_codesign_status reports persistent signer and flags ad-hoc CLI divergence");
}

void test_audio_file_errors_and_safety() {
    namespace fs = std::filesystem;
    char dir_tmpl[] = "/tmp/ane-dictate-audiofile-test.XXXXXX";
    const char *made = mkdtemp(dir_tmpl);
    if (!made)
        std::abort();
    const fs::path dir(made);
    const fs::path bad = dir / "not_audio.wav";
    {
        std::ofstream out(bad);
        out << "not a wav file\n";
    }
    bool threw_missing = false;
    try {
        AudioFile af((dir / "does_not_exist.wav").string());
        (void)af;
    } catch (const std::runtime_error &) {
        threw_missing = true;
    }
    check(threw_missing, "AudioFile throws on missing file");

    bool threw_corrupt = false;
    try {
        AudioFile af(bad.string());
        (void)af;
    } catch (const std::runtime_error &) {
        threw_corrupt = true;
    }
    check(threw_corrupt, "AudioFile throws on non-audio file");

    std::error_code ec;
    fs::remove_all(dir, ec);
}
} // namespace

int main(int argc, char **argv) {
    const bool device = argc == 2 && !std::strcmp(argv[1], "--device");
    test_wake_signal_max_deadline();
    test_recorder_rt_ingest_and_overflow();
    test_recorder_f32_headroom_and_nonfinite_safety();
    test_recorder_level_callback_atomicity();
    test_hotkey_filter();
    test_composed_character_backspace_counts();
    test_ax_text_surface_injection_and_fallbacks();
    test_accessibility_status_report();
    test_audio_file_errors_and_safety();
    {
        // Not recording: there is nothing to wait for, whatever the deadline.
        Recorder r;
        const auto t = Clock::now();
        check(r.wait_for(1600, t + milliseconds(2000), [] { return false; }) == Recorder::Wake::stopped,
              "wait_for without a recording returns stopped");
        check(r.wait_for(1600, t + milliseconds(2000), [] { return true; }) == Recorder::Wake::interrupted,
              "an interruption is reported first");
        check(ms_from(t) < 500.0, "and neither waits");
        const auto empty_slice = r.slice_from(0);
        check(empty_slice.samples.empty() && empty_slice.start == 0 && empty_slice.end == 0,
              "slice_from on idle recorder is empty");
    }
    {
        // Sliding window cap (used by Recorder::start(Mode::sliding_window)) and zero-mic bounded sliding discard.
        static_assert(audio::capture_buffer_count == 10);
        static_assert(audio::capture_buffer_samples == 256);
        static_assert(1024 % audio::capture_buffer_samples == 0, "16 ms buffers divide 64 ms MacBook bursts evenly");
        static_assert(audio::window_cap_samples == 60 * audio::sample_rate);

        SampleWindow win;
        win.reset(SampleWindow::Mode::sliding_window, audio::window_cap_samples);
        check(win.capacity() >= audio::window_cap_samples, "sliding recorder reserves window_cap_samples");

        // Saturates at window_cap_samples if reader stalls.
        const size_t first_accept = win.accept(audio::window_cap_samples + 1000);
        check(first_accept == audio::window_cap_samples, "capped sliding window stops at window_cap_samples");
        for (size_t i = 0; i < first_accept; ++i)
            win.push(0.f);
        check(win.accept(100) == 0 && win.held() == audio::window_cap_samples, "stalled reader cannot grow past cap");

        // Sliding discard_before (as in zero-mic Live::session) keeps held samples bounded <= discard_step + 1 s
        // while preserving monotonic absolute end().
        win.reset(SampleWindow::Mode::sliding_window, audio::window_cap_samples);
        constexpr size_t total = 20 * audio::sample_rate;
        size_t max_held = 0;
        for (size_t fed = 0; fed < total; fed += audio::live_tick_samples) {
            const size_t keep = win.accept(audio::live_tick_samples);
            check(keep == audio::live_tick_samples, "sliding discard keeps room for incoming ticks");
            for (size_t i = 0; i < keep; ++i)
                win.push(0.f);
            const size_t abs_end = win.end();
            win.discard_before(abs_end > audio::sample_rate ? abs_end - audio::sample_rate : 0);
            max_held = std::max(max_held, win.held());
        }
        check(win.end() == total, "sliding discard preserves monotonic total sample count");
        check(max_held <= SampleWindow::discard_step + audio::sample_rate,
              "sliding discard bounds held samples to <= discard_step + 1 s");
        check(win.base() >= SampleWindow::discard_step, "sliding discard compacted base_");
    }
    if (!device) {
        if (failures)
            return EXIT_FAILURE;
        std::puts("recorder-test: all passed (no device; run with --device to record)");
        return EXIT_SUCCESS;
    }

    Recorder r;
    try {
        r.start(SampleWindow::Mode::sliding_window);
    } catch (const std::exception &e) {
        std::printf("recorder-test: skipped, no input device: %s\n", e.what());
        return 77;
    }
    {
        // Audio wakes the waiter as soon as the sample asked for is there: ticks of 100 ms, not a poll interval.
        const auto t = Clock::now();
        size_t at = 0;
        double worst_ms = 0.0;
        for (int tick = 0; tick < 3; ++tick) {
            at += 1600;
            const auto before = Clock::now();
            const auto wake = r.wait_for(at, before + milliseconds(3000), [] { return false; });
            check(wake == Recorder::Wake::audio, "audio wakes wait_for");
            check(r.snapshot(0).size() >= at, "the samples waited for are recorded");
            worst_ms = std::max(worst_ms, ms_from(before));
        }
        std::printf("recorder-test: 3 ticks of 100 ms in %.0f ms, longest wait %.0f ms\n", ms_from(t), worst_ms);
        check(ms_from(t) < 1500.0, "300 ms of audio arrive in well under the watchdog time");
    }
    {
        // A sample that does not come within the deadline is a timeout: the watchdog of a stalled microphone.
        const auto t = Clock::now();
        check(r.wait_for(size_t(1) << 40, t + milliseconds(150), [] { return false; }) == Recorder::Wake::timeout,
              "a sample that never comes times out");
        check(ms_from(t) >= 140.0 && ms_from(t) < 1000.0, "at the deadline");
    }
    {
        // interrupt() from another thread (a hotkey) ends the wait at once, and the request is not lost when it
        // comes before the wait.
        std::atomic<bool> request{false};
        std::thread hotkey([&] {
            std::this_thread::sleep_for(milliseconds(100));
            request = true;
            r.interrupt();
        });
        const auto t = Clock::now();
        const auto wake = r.wait_for(size_t(1) << 40, t + milliseconds(3000), [&] { return request.load(); });
        hotkey.join();
        check(wake == Recorder::Wake::interrupted, "interrupt() wakes wait_for");
        check(ms_from(t) < 1000.0, "long before the deadline");
        check(r.wait_for(size_t(1) << 40, Clock::now() + milliseconds(3000), [&] { return request.load(); }) ==
                  Recorder::Wake::interrupted,
              "a request posted before the wait is seen on entry");
    }
    {
        // abort() from another thread (a socket client) ends the wait as stopped.
        std::thread client([&] {
            std::this_thread::sleep_for(milliseconds(100));
            r.abort();
        });
        const auto t = Clock::now();
        const auto wake = r.wait_for(size_t(1) << 40, t + milliseconds(3000), [] { return false; });
        client.join();
        check(wake == Recorder::Wake::stopped, "abort() wakes wait_for as stopped");
        check(ms_from(t) < 1000.0, "long before the deadline");
    }
    if (failures)
        return EXIT_FAILURE;
    std::puts("recorder-test: all passed");
    return EXIT_SUCCESS;
}
