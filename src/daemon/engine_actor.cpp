#include "daemon/engine_actor.hpp"

#include "core/audio_io.hpp"
#include "platform/macos.hpp"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <exception>
#include <malloc/malloc.h>
#include <optional>
#include <pthread/qos.h>
#include <stdexcept>
#include <utility>

namespace dictate {
namespace {

constexpr auto audio_stall = std::chrono::milliseconds(3000);
constexpr auto audio_startup_stall = std::chrono::milliseconds(5000);
constexpr size_t max_untyped_live_bytes = 16384;
static_assert(stream_rate == audio::sample_rate && window_limit < max_piece_samples);

// Collapses pretty-printed JSON whitespace to a single wire line while preserving RFC 8259 validity
// (all newlines inside JSON strings are already escaped as "\\n" by format_diag_trace_json).
std::string compact_single_line_json(std::string json) {
    for (char &c : json) {
        if (c == '\n' || c == '\r')
            c = ' ';
    }
    while (!json.empty() && json.back() == ' ')
        json.pop_back();
    return json;
}

constexpr uint8_t diag_emit_flags(bool ok, TextInjectionMode mode) noexcept {
    if (!ok)
        return 0u;
    return static_cast<uint8_t>(1u | (mode == TextInjectionMode::ax_selected_text ? 2u : 0u));
}

} // namespace

std::string Engine::diag_trace_json() const { return compact_single_line_json(diag_trace_.format_json()); }

void Engine::log_pass(const char *source, size_t samples, Clock::time_point start) const {
    const auto &timing = transcriber.timing();
    std::fprintf(stderr,
                 "ane-dictate: %s %.2f s in %zu chunk(s): %.1f ms (frontend %.1f, %s %.1f, decoder %.1f, "
                 "exact_window_hits %zu)\n",
                 source, double(samples) / sample_rate, timing.chunks, ms_since(start), timing.frontend_ms,
                 transcriber.encoder_device(), timing.encoder_ms, timing.decoder_ms, timing.exact_window_hits);
}

void Engine::trim_idle_scratch() noexcept {
    if (!scratch_dirty_)
        return;
    scratch_dirty_ = false;
    try {
        transcriber.trim_idle_scratch();
    } catch (...) {
    }
    malloc_zone_pressure_relief(nullptr, 0);
}

std::string Engine::transcribe(const std::vector<float> &samples, Language lang, const char *source) {
    scratch_dirty_ = true;
    const auto t = Clock::now();
    auto text = transcriber(samples, lang);
    const double elapsed_ms = ms_since(t);
    record_diag(DiagKind::asr_eval, clamp_ms_i32(elapsed_ms), clamp_i32((samples.size() * 1000u) / sample_rate),
                source ? std::string_view(source) : std::string_view("batch"));
    log_pass(source, samples.size(), t);
    return text;
}

std::vector<Word> Engine::live_words(const float *samples, size_t n, LiveStream::Pass pass) {
    scratch_dirty_ = true;
    const auto t = Clock::now();
    auto words = transcriber.words(samples, n, language);
    const double elapsed_ms = ms_since(t);
    record_diag(DiagKind::asr_eval, clamp_ms_i32(elapsed_ms), clamp_i32((n * 1000u) / sample_rate),
                pass_diag_tag(pass), static_cast<uint8_t>(pass));
    switch (pass) {
    case LiveStream::Pass::tick:
        break;
    case LiveStream::Pass::long_cut:
        log_pass("live window", n, t);
        break;
    case LiveStream::Pass::finish:
        log_pass("live dictation", n, t);
        break;
    }
    return words;
}

EngineActor::EngineActor(Engine &engine, Hud *hud, Config config, std::shared_ptr<WakeSignal> wake,
                         ReactorWake completion_wake, std::function<void()> on_empty_pop,
                         std::shared_ptr<WakeSignal> modifier_release_wake, LiveOutputPort output)
    : engine_(engine), hud_(hud), max_samples_(config.max_samples), voice_commands_(config.voice_commands),
      idle_trim_delay_(config.idle_trim_delay), output_(std::move(output)), wake_(std::move(wake)),
      modifier_release_wake_(std::move(modifier_release_wake)),
      mailbox_(std::make_shared<HotkeyMailbox>(wake_)), completion_wake_(completion_wake),
      on_empty_pop_(std::move(on_empty_pop)), thread_([this] { run(); }) {}

EngineActor::~EngineActor() {
    mailbox_->post(HotkeyRequest::quit);
    if (thread_.joinable())
        thread_.join();
}

void EngineActor::apply_hud_effects(const SessionEffects &fx, bool allow_hud_set) {
    if (!hud_)
        return;
    if (fx.hud_session_active && *fx.hud_session_active)
        hud_->set_session_active(true);
    if (allow_hud_set && fx.hud_set)
        hud_->set(*fx.hud_set);
    if (fx.hud_session_active && !*fx.hud_session_active)
        hud_->set_session_active(false);
}

void EngineActor::clear_untyped_commits() noexcept {
    untyped_commits_.clear();
    untyped_bytes_ = 0;
}

void EngineActor::notify_accessibility_untrusted() {
    if (hud_ && engine_.is_live())
        hud_->set(HudState::error, {{}, "Allow Accessibility in Settings"});
    if (!std::exchange(untrusted_logged_, true)) {
        engine_.record_diag(DiagKind::warning, 0, 0, "ax_untrusted");
        output_.prompt_trust();
        std::fprintf(stderr,
                     "ane-dictate: cannot type: allow %s in System Settings -> Privacy & Security -> "
                     "Accessibility (buffering dictated text until allowed in this session)\n",
                     executable_path().c_str());
    }
}

EngineActor::SpanEmit EngineActor::apply_and_type_span(const std::string &span, size_t &typed_words) {
    VoiceEditAction action = voice_cmd_.process(span, voice_commands_);
    const size_t erase_count =
        !action.erased_text.empty() ? count_composed_characters(action.erased_text) : action.erase_utf8_chars;
    const TextInjectionMode mode = output_.edit(erase_count, action.insert_text, modifier_release_wake_.get());
    const size_t delta = count_typed_words(action.insert_text, typed_words);
    typed_words += delta;
    return {delta, erase_count, mode, std::move(action)};
}

EngineActor::EmitResult EngineActor::emit_live_text(const std::string &text, size_t &typed_words, bool record_commits) {
    if (is_cancelled() || !engine_.is_live())
        return {};
    if (text.empty() && untyped_commits_.empty()) {
        // While untrusted, keep returning ok=false so the Accessibility error stays pinned on the HUD until
        // trust is granted, then recover immediately on the next 100 ms tick even during silence.
        if (untrusted_logged_) {
            if (!output_.is_trusted())
                return {false, 0, 0, TextInjectionMode::none, {}};
            engine_.set_accessibility_trusted(true);
            untrusted_logged_ = false;
        }
        return {};
    }
    const bool ax_ok = output_.is_trusted();
    engine_.set_accessibility_trusted(ax_ok);
    if (!ax_ok) {
        if (!text.empty() && untyped_bytes_ + text.size() <= max_untyped_live_bytes) {
            untyped_bytes_ += text.size();
            untyped_commits_.push_back(text);
        }
        notify_accessibility_untrusted();
        return {false, 0, 0, TextInjectionMode::none, {}};
    }
    untrusted_logged_ = false;
    EmitResult out{};
    const auto emit_span = [&](const std::string &span) {
        SpanEmit se = apply_and_type_span(span, typed_words);
        out.delta_words += se.delta_words;
        out.erased_clusters += se.erased_clusters;
        if (se.mode != TextInjectionMode::none)
            out.mode = se.mode;
        out.action = std::move(se.action);
        if (record_commits) {
            engine_.record_diag(DiagKind::word_commit, clamp_i32(se.delta_words), clamp_i32(se.erased_clusters),
                                voice_command_name(out.action.command), diag_emit_flags(true, se.mode));
        }
    };
    if (!untyped_commits_.empty()) {
        std::vector<std::string> pending = std::move(untyped_commits_);
        clear_untyped_commits();
        for (const std::string &buffered : pending)
            emit_span(buffered);
    }
    if (!text.empty())
        emit_span(text);
    return out;
}

bool EngineActor::record_audio_health(size_t &last_dropped, size_t &last_recoveries) noexcept {
    const size_t cur_dropped = engine_.recorder.dropped_samples();
    if (cur_dropped > last_dropped) {
        engine_.record_diag(DiagKind::mic_drop, clamp_i32(cur_dropped - last_dropped), clamp_i32(cur_dropped),
                            "spsc_ring");
        last_dropped = cur_dropped;
    }
    const size_t cur_rec = engine_.recorder.recovery_count();
    if (cur_rec > last_recoveries) {
        engine_.record_diag(DiagKind::route_change, clamp_i32(cur_rec - last_recoveries), clamp_i32(cur_rec),
                            "coreaudio");
        last_recoveries = cur_rec;
        return true;
    }
    return false;
}

std::string EngineActor::handle_socket_call(const SocketCall &call) {
    struct RestoreActiveLanguages {
        Transcriber &tr;
        LanguageMask prev;
        bool active = false;
        ~RestoreActiveLanguages() {
            if (active)
                tr.set_active_languages(prev);
        }
    };
    switch (call.kind) {
    case SocketCall::Kind::transcribe: {
        if (engine_.session_state() != SessionState::idle)
            return "ERR busy: recording in progress";
        // Read the WAV on the actor thread so disk I/O never blocks the kqueue reactor.
        const auto samples = read_wav(call.arg);
        const bool override_langs = call.active_languages != engine_.active_languages;
        RestoreActiveLanguages restore{engine_.transcriber, engine_.active_languages, override_langs};
        if (override_langs)
            engine_.transcriber.set_active_languages(call.active_languages);
        return "OK " + engine_.transcribe(samples, call.lang, "file");
    }
    case SocketCall::Kind::start: {
        const auto fx = engine_.transition(SessionEvent::socket_start);
        if (!fx.accepted)
            throw std::runtime_error(std::string(fx.error));
        try {
            if (fx.start_socket) {
                socket_start_dropped_ = engine_.recorder.dropped_samples();
                engine_.recorder.start(SampleWindow::Mode::unbounded);
                socket_last_recoveries_ = engine_.recorder.recovery_count();
                socket_route_grace_ = true;
                engine_.record_diag(DiagKind::mic_start, clamp_i32(sample_rate), 0, "socket");
            }
        } catch (...) {
            engine_.record_diag(DiagKind::error, 0, 0, "mic_start_failed");
            (void)engine_.transition(SessionEvent::abort);
            throw;
        }
        return "OK";
    }
    case SocketCall::Kind::stop: {
        const auto fx = engine_.transition(SessionEvent::socket_stop);
        if (!fx.accepted)
            throw std::runtime_error(std::string(fx.error));
        const auto samples = fx.stop_socket ? engine_.recorder.stop() : std::vector<float>{};
        (void)record_audio_health(socket_start_dropped_, socket_last_recoveries_);
        const bool silent = is_silent(samples);
        engine_.record_diag(DiagKind::mic_stop, clamp_i32(samples.size()), silent ? 1 : 0, "socket");
        if (silent) {
            std::fprintf(stderr, "ane-dictate: dictation %.2f s: no speech\n",
                         double(samples.size()) / sample_rate);
            return "OK";
        }
        const bool override_langs = call.active_languages != engine_.active_languages;
        RestoreActiveLanguages restore{engine_.transcriber, engine_.active_languages, override_langs};
        if (override_langs)
            engine_.transcriber.set_active_languages(call.active_languages);
        return "OK " + engine_.transcribe(samples, call.lang, "dictation");
    }
    case SocketCall::Kind::reload_vocab: {
        if (engine_.session_state() != SessionState::idle)
            return "ERR busy: recording in progress";
        const std::string target = call.arg.empty() ? engine_.vocab_path : call.arg;
        engine_.transcriber.set_vocab(target);
        engine_.vocab_path = target;
        return target.empty() ? "OK cleared" : "OK " + target;
    }
    }
    throw std::runtime_error("unknown socket command");
}

void EngineActor::abort_socket_recording(size_t drained, std::string_view tag) {
    const SessionEffects fx = engine_.transition(SessionEvent::abort);
    if (fx.abort_all) {
        engine_.recorder.abort();
        engine_.record_diag(DiagKind::mic_stop, clamp_i32(drained), 0, tag);
    }
}

void EngineActor::execute_abort(uint64_t target) {
    clear_untyped_commits();
    const auto fx = engine_.transition(SessionEvent::abort);
    if (fx.abort_all) {
        engine_.recorder.abort();
        engine_.record_diag(DiagKind::mic_stop, 0, 0, "abort");
    }
    apply_hud_effects(fx);
    handled_abort_seq_.store(target, std::memory_order_release);
}

bool EngineActor::handle_pending_abort() {
    const uint64_t target = abort_seq_.load(std::memory_order_acquire);
    if (target <= handled_abort_seq_.load(std::memory_order_relaxed))
        return false;
    execute_abort(target);
    return true;
}

void EngineActor::drain_socket_calls() {
    uint8_t slot_idx = 0;
    size_t processed = 0;
    while (!mailbox_->quitting() && processed < max_pending_calls) {
        if (!submit_queue_.try_pop(slot_idx)) {
            if (on_empty_pop_)
                on_empty_pop_();
            break;
        }
        ++processed;
        if (slot_idx >= max_pending_calls)
            continue;
        SocketCall &call = call_pool_[slot_idx];
        // Apply any abort submitted before this call so abort boundaries around intervening STOPs stay intact.
        const uint64_t handled = handled_abort_seq_.load(std::memory_order_relaxed);
        if (call.abort_watermark > handled)
            execute_abort(call.abort_watermark);
        // Reject any START, STOP, or TRANSCRIBE superseded by a newer ABORT (already applied or pending).
        // Execute the superseding abort BEFORE publishing "ERR aborted" so callers never observe an active
        // microphone or non-idle SessionState after receiving their abort rejection.
        const uint64_t applied = handled_abort_seq_.load(std::memory_order_relaxed);
        const uint64_t latest_abort = std::max(applied, abort_seq_.load(std::memory_order_acquire));
        const bool abort_supersedes =
            call.kind == SocketCall::Kind::start || call.kind == SocketCall::Kind::stop ||
            call.kind == SocketCall::Kind::transcribe;
        if (abort_supersedes && (call.abort_watermark < applied || latest_abort > call.seq)) {
            if (latest_abort > applied)
                execute_abort(latest_abort);
            call.reply = "ERR aborted";
        } else {
            try {
                call.reply = handle_socket_call(call);
            } catch (const std::exception &e) {
                engine_.record_diag(DiagKind::error, static_cast<int32_t>(call.kind), 0, "socket_call_error");
                call.reply = std::string("ERR ") + e.what();
            } catch (...) {
                engine_.record_diag(DiagKind::error, static_cast<int32_t>(call.kind), 0, "socket_call_error");
                call.reply = "ERR internal daemon error";
            }
        }
        call.arg.clear();
        if (!complete_queue_.try_push(slot_idx)) {
            engine_.record_diag(DiagKind::error, static_cast<int32_t>(slot_idx), 0, "complete_queue_full");
            std::fprintf(stderr, "ane-dictate: internal error: complete_queue full for slot %u\n",
                         unsigned(slot_idx));
            std::abort();
        }
        completion_wake_.signal();
    }
    if (!mailbox_->quitting())
        (void)handle_pending_abort();
}

void EngineActor::cancel(std::string_view error_msg) {
    clear_untyped_commits();
    const SessionEffects fx = engine_.transition(SessionEvent::live_cancel);
    if (!fx.accepted)
        return;
    if (fx.abort_all)
        engine_.recorder.abort();
    engine_.record_diag(DiagKind::mic_stop, 0, 0, error_msg.empty() ? "live_cancel" : "live_error");
    if (hud_ && !error_msg.empty())
        hud_->set(HudState::error, {{}, error_msg});
    apply_hud_effects(fx, /*allow_hud_set=*/error_msg.empty());
    std::fputs("ane-dictate: live dictation cancelled\n", stderr);
}

void EngineActor::cancel_on_mailbox_request(HotkeyRequest req) {
    if (req == HotkeyRequest::system_sleep) {
        engine_.record_diag(DiagKind::warning, clamp_i32(engine_.recorder.drain()), 0, "system_sleep");
        std::fputs("ane-dictate: system going to sleep; cancelling live dictation\n", stderr);
    }
    cancel();
}

bool EngineActor::poll_finalize_preempted() {
    if (handle_pending_abort())
        return true;
    if (mailbox_->cancelled()) {
        cancel_on_mailbox_request(mailbox_->take_pending());
        return true;
    }
    return false;
}

void EngineActor::finish(LiveStream &stream, size_t typed_words, size_t &last_dropped, size_t &last_recoveries) {
    if (poll_finalize_preempted())
        return;
    std::vector<float> tail;
    size_t total_samples = 0;
    float peak = 0.f;
    const SessionEffects begin_fx = engine_.transition(SessionEvent::live_begin_finalize);
    if (!begin_fx.accepted)
        return;
    struct DeferredAudioClose {
        const RecorderPort &r;
        bool active = false;
        ~DeferredAudioClose() {
            if (active)
                r.finish_stop();
        }
    } deferred_close{engine_.recorder, begin_fx.stop_live};
    if (begin_fx.stop_live) {
        auto slice = engine_.recorder.freeze_slice_from(stream.offset());
        if (slice.start > stream.offset() && stream.phase() == LiveStream::Phase::listening)
            stream.rebase(slice.start);
        tail = std::move(slice.samples);
        total_samples = slice.end;
        peak = engine_.recorder.peak();
        (void)record_audio_health(last_dropped, last_recoveries);
    }
    if (poll_finalize_preempted())
        return;
    const std::string emitted =
        stream.finish_with(tail.data(), tail.size(),
                           [this, &begin_fx](const float *samples, size_t n, LiveStream::Pass pass) {
                               if (engine_.session_state() != SessionState::live_finalizing)
                                   return std::vector<Word>{};
                               if (hud_ && begin_fx.hud_set)
                                   hud_->set(*begin_fx.hud_set);
                               return engine_.live_words(samples, n, pass);
                           })
            .text();
    if (poll_finalize_preempted() || !engine_.is_live())
        return;
    const EmitResult typed = emit_live_text(emitted, typed_words, /*record_commits=*/false);
    if (!typed.ok && untyped_bytes_ > 0) {
        std::fprintf(stderr,
                     "ane-dictate: live dictation stopped without Accessibility (%zu buffered byte(s) dropped)\n",
                     untyped_bytes_);
    }
    clear_untyped_commits();
    if (poll_finalize_preempted())
        return;
    engine_.record_diag(DiagKind::final_flush, clamp_i32(typed.delta_words),
                        clamp_i32((total_samples * 1000u) / sample_rate),
                        voice_command_name(typed.action.command), diag_emit_flags(typed.ok, typed.mode));
    engine_.record_diag(DiagKind::mic_stop, clamp_i32(total_samples), clamp_i32(typed_words), "live");
    // Finish physical capture teardown before publishing SessionState::idle so SessionState and CaptureState
    // never diverge; DeferredAudioClose remains active for early-return / cancel / exception unwinds.
    if (deferred_close.active) {
        deferred_close.active = false;
        engine_.recorder.finish_stop();
    }
    const SessionEffects end_fx = engine_.transition(SessionEvent::live_finish_complete);
    if (!end_fx.accepted)
        return;
    apply_hud_effects(end_fx, /*allow_hud_set=*/typed.ok); // keep Accessibility error visible when !typed.ok
    std::fprintf(stderr, "ane-dictate: live dictation stopped (%.2f s, peak %.4f, %zu word(s))\n",
                 double(total_samples) / sample_rate, double(peak), typed_words);
}

void EngineActor::session() {
    const auto fx = engine_.transition(SessionEvent::live_start);
    if (!fx.accepted) {
        if (fx.hud_set && hud_)
            hud_->set(*fx.hud_set, {{}, fx.error});
        std::fputs("ane-dictate: live dictation not started: recording for a socket client\n", stderr);
        return;
    }
    apply_hud_effects(fx);
    size_t last_dropped = engine_.recorder.dropped_samples();
    size_t last_recoveries = 0;
    try {
        if (fx.start_live) {
            engine_.recorder.start(SampleWindow::Mode::sliding_window);
            last_recoveries = engine_.recorder.recovery_count();
            engine_.record_diag(DiagKind::mic_start, clamp_i32(sample_rate), 1, "live");
        }
    } catch (const std::exception &e) {
        engine_.record_diag(DiagKind::error, 0, 0, "mic_start_failed");
        (void)engine_.transition(SessionEvent::abort);
        if (hud_) {
            hud_->set_session_active(false);
            hud_->set(HudState::error, {{}, "Microphone unavailable"});
        }
        std::fprintf(stderr, "ane-dictate: live dictation not started: %s\n", e.what());
        return;
    }
    std::fputs("ane-dictate: live dictation started\n", stderr);
    LiveStream stream;
    voice_cmd_.reset();
    size_t typed_words = 0;
    untrusted_logged_ = false;
    clear_untyped_commits();
    const bool initial_ax_ok = output_.is_trusted();
    engine_.set_accessibility_trusted(initial_ax_ok);
    if (!initial_ax_ok)
        notify_accessibility_untrusted();
    bool zero_mic_logged = false;
    bool route_grace = true;
    std::optional<HudSnapshot> shown;
    const LiveStream::TranscribeSpan transcribe = [this](const float *samples, size_t n, LiveStream::Pass pass) {
        return engine_.live_words(samples, n, pass);
    };
    for (size_t wake_at = LiveStream::min_window;;) {
        const auto stall_budget = route_grace ? audio_startup_stall : audio_stall;
        const auto wake = engine_.recorder.wait_for(wake_at, Clock::now() + stall_budget,
                                                    [this] { return has_pending_work(); });
        drain_socket_calls();
        switch (mailbox_->take_pending()) {
        case HotkeyRequest::quit:
        case HotkeyRequest::cancel:
            return cancel();
        case HotkeyRequest::system_sleep:
            return cancel_on_mailbox_request(HotkeyRequest::system_sleep);
        case HotkeyRequest::toggle:
            return finish(stream, typed_words, last_dropped, last_recoveries);
        case HotkeyRequest::none:
            break;
        }
        if (engine_.session_state() != SessionState::live_active) {
            clear_untyped_commits();
            std::fputs("ane-dictate: live dictation aborted by a socket client\n", stderr);
            return;
        }
        if (is_cancelled())
            continue;
        const auto window = engine_.recorder.view_from(stream.offset());
        const bool recovered = record_audio_health(last_dropped, last_recoveries);
        const size_t total_samples = window.view.end;
        route_grace = (total_samples == 0) || recovered;
        if (window.view.start > stream.offset() && stream.phase() == LiveStream::Phase::listening)
            stream.rebase(window.view.start);
        if (max_samples_ && total_samples >= max_samples_) {
            std::fprintf(stderr, "ane-dictate: live dictation reached the max_minutes limit (%zu min)\n",
                         max_samples_ / (60 * sample_rate));
            return finish(stream, typed_words, last_dropped, last_recoveries);
        }
        wake_at = LiveStream::next_tick_sample(wake_at, total_samples);
        const bool stalled = wake == Recorder::Wake::timeout || wake == Recorder::Wake::stopped;
        const bool zero_mic = !stalled && total_samples >= sample_rate * 3 / 2 && engine_.recorder.peak() == 0.f;
        if (stalled) {
            engine_.record_diag(DiagKind::error, clamp_i32(total_samples), 0, "mic_stalled");
            std::fputs("ane-dictate: live dictation cancelled: microphone stopped producing audio\n", stderr);
            return cancel("Microphone stopped");
        }
        if (zero_mic) {
            engine_.recorder.discard_before(total_samples > sample_rate ? total_samples - sample_rate : 0);
            if (!zero_mic_logged) {
                zero_mic_logged = true;
                engine_.record_diag(DiagKind::warning, clamp_i32(total_samples), 0, "zero_mic");
                std::fprintf(stderr,
                             "ane-dictate: microphone produced all-zero audio; allow %s in System Settings -> "
                             "Privacy & Security -> Microphone\n",
                             executable_path().c_str());
            }
            if (hud_ && engine_.session_state() == SessionState::live_active) {
                hud_->set(HudState::error, {{}, "Allow Microphone in Settings"});
                shown.reset();
            }
            continue;
        }
        const std::string text = stream.step(window.view.data, window.view.size, transcribe).text();
        // Everything before the window is transcribed and typed; this is what keeps an unlimited
        // session's memory at the size of its window.
        engine_.recorder.discard_before(stream.offset());
        const EmitResult typed = emit_live_text(text, typed_words, /*record_commits=*/true);
        if (!typed.ok) {
            shown.reset(); // the error is on show; draw the words again once there is something new
            continue;
        }
        if (hud_ && !is_cancelled() && engine_.session_state() == SessionState::live_active) {
            auto snapshot = stream.hud_snapshot();
            if (!shown || !(*shown == snapshot)) {
                HudUpdate update;
                update.live = &snapshot;
                hud_->set_decidedness(snapshot.decidedness);
                hud_->set(HudState::listening, update);
                shown = std::move(snapshot);
            }
        }
    }
}

void EngineActor::wait_while_socket_recording() {
    const size_t drained = engine_.recorder.drain();
    const bool recovered = record_audio_health(socket_start_dropped_, socket_last_recoveries_);
    socket_route_grace_ = (drained == 0) || recovered;
    if (has_pending_work())
        return;
    const auto stall_budget = socket_route_grace_ ? audio_startup_stall : audio_stall;
    const Recorder::Wake wake = engine_.recorder.wait_for(drained + sample_rate, Clock::now() + stall_budget,
                                                          [this] { return has_pending_work(); });
    switch (wake) {
    case Recorder::Wake::audio:
    case Recorder::Wake::interrupted:
        break;
    case Recorder::Wake::timeout:
        engine_.record_diag(DiagKind::error, clamp_i32(drained), 0, "mic_stalled");
        std::fputs("ane-dictate: socket recording aborted: microphone stopped producing audio\n", stderr);
        abort_socket_recording(drained, "mic_stalled");
        break;
    case Recorder::Wake::stopped:
        if (!has_pending_work())
            wake_->wait();
        break;
    }
}

void EngineActor::wait_while_idle() {
    if (has_pending_work())
        return;
    if (idle_trim_delay_.count() > 0 && engine_.scratch_dirty()) {
        const bool woke = wake_->wait_until(Clock::now() + idle_trim_delay_);
        if (!woke && engine_.session_state() == SessionState::idle && !has_pending_work())
            engine_.trim_idle_scratch();
    } else {
        wake_->wait();
    }
}

void EngineActor::run() {
    (void)pthread_set_qos_class_self_np(QOS_CLASS_USER_INTERACTIVE, 0);
    for (;;) {
        drain_socket_calls();
        switch (mailbox_->take_pending()) {
        case HotkeyRequest::quit:
            return;
        case HotkeyRequest::toggle:
            try {
                session();
            } catch (const std::exception &e) {
                engine_.record_diag(DiagKind::error, 0, 0, "live_exception");
                std::fprintf(stderr, "ane-dictate: live dictation failed: %s\n", e.what());
                cancel();
            }
            break;
        case HotkeyRequest::system_sleep:
            if (engine_.session_state() == SessionState::socket_recording) {
                const size_t drained = engine_.recorder.drain();
                engine_.record_diag(DiagKind::warning, clamp_i32(drained), 0, "system_sleep");
                std::fputs("ane-dictate: system going to sleep; aborting socket recording\n", stderr);
                abort_socket_recording(drained, "system_sleep");
            }
            break;
        case HotkeyRequest::none:
        case HotkeyRequest::cancel:
            if (engine_.session_state() == SessionState::socket_recording)
                wait_while_socket_recording();
            else
                wait_while_idle();
            break;
        }
    }
}

bool EngineActor::submit(uint64_t request_id, SocketCall::Kind kind, Language lang, std::string arg,
                         LanguageMask active_languages) {
    uint8_t slot_idx = max_pending_calls;
    for (uint8_t i = 0; i < max_pending_calls; ++i) {
        if (!slot_in_use_[i]) {
            slot_idx = i;
            break;
        }
    }
    if (slot_idx == max_pending_calls)
        return false;
    SocketCall &slot = call_pool_[slot_idx];
    slot.request_id = request_id;
    slot.seq = ++next_dispatch_seq_;
    slot.abort_watermark = reactor_abort_seq_;
    slot.kind = kind;
    slot.lang = lang;
    slot.active_languages = active_languages;
    slot.arg = std::move(arg);
    slot.reply.clear();
    slot_in_use_[slot_idx] = true;
    if (!submit_queue_.try_push(slot_idx)) {
        slot_in_use_[slot_idx] = false;
        return false;
    }
    wake_->signal();
    return true;
}

} // namespace dictate
