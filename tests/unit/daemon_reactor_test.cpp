// Proves the daemon kqueue ClientReactor stays strictly non-blocking while EngineActor executes slow inference:
// - STATUS, TRACE, and ABORT complete in < 10 ms while a slow TRANSCRIBE is in flight on EngineActor.
// - Bounded SocketCall pool (cap 4) fails fast with "ERR busy" on the 5th concurrent async request without
//   blocking control commands.
// - Disconnecting a pending client never crashes, leaks slots, or stalls subsequent requests.
#include "asr/transcriber.hpp"
#include "core/sample_window.hpp"
#include "core/spsc_queue.hpp"
#include "daemon/hotkey_mailbox.hpp"
#include "daemon/ipc.hpp"
#include "daemon/ports.hpp"
#include "daemon/session_fsm.hpp"
#include "daemon/server.hpp"
#include "platform/macos.hpp"
#include "platform/recorder.hpp"
#include "platform/wake_signal.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <functional>
#include <memory>
#include <string>
#include <string_view>
#include <sys/event.h>
#include <sys/socket.h>
#include <sys/un.h>
#include <thread>
#include <unistd.h>
#include <vector>

using namespace dictate;
using namespace dictate::ipc;

namespace dictate::detail {
void serve_for_test(
    Transcriber &transcriber, const ServeOptions &options, std::shared_ptr<WakeSignal> wake,
    const std::function<void(int kq_fd, uintptr_t shutdown_ident)> &on_ready, std::function<void()> on_empty_pop,
    std::function<bool(RecorderOp cmd, SampleWindow::Mode mode, size_t arg, Recorder::AudioSlice *out_slice,
                       std::vector<float> *out_samples, size_t *out_count, Recorder::CaptureState *out_state)>
        on_recorder_op,
    std::function<Recorder::Wake(size_t until_sample, Clock::time_point deadline,
                                 const std::function<bool()> &interrupted)>
        on_wait_for);

void serve_for_test_live(
    Transcriber &transcriber, const ServeOptions &options, std::shared_ptr<WakeSignal> wake,
    const std::function<void(int kq_fd, uintptr_t shutdown_ident)> &on_ready,
    const std::function<void(std::function<void(bool cancel)>)> &on_live_control,
    std::function<bool(RecorderOp cmd, SampleWindow::Mode mode, size_t arg, Recorder::AudioSlice *out_slice,
                       std::vector<float> *out_samples, size_t *out_count, Recorder::CaptureState *out_state)>
        on_recorder_op,
    std::function<Recorder::Wake(size_t until_sample, Clock::time_point deadline,
                                 const std::function<bool()> &interrupted)>
        on_wait_for,
    std::function<bool()> is_trusted, std::function<void()> on_prompt,
    std::function<void(std::string_view)> on_type, std::function<void(size_t)> on_erase,
    const std::function<void(std::function<void()>)> &on_sleep_control = {});
} // namespace dictate::detail

namespace {
int failures = 0;

void check(bool ok, const char *what) {
    if (ok)
        return;
    std::fprintf(stderr, "FAIL %s\n", what);
    ++failures;
}

void write_le16(std::vector<uint8_t> &out, uint16_t v) {
    out.push_back(static_cast<uint8_t>(v & 0xFFu));
    out.push_back(static_cast<uint8_t>((v >> 8u) & 0xFFu));
}

void write_le32(std::vector<uint8_t> &out, uint32_t v) {
    out.push_back(static_cast<uint8_t>(v & 0xFFu));
    out.push_back(static_cast<uint8_t>((v >> 8u) & 0xFFu));
    out.push_back(static_cast<uint8_t>((v >> 16u) & 0xFFu));
    out.push_back(static_cast<uint8_t>((v >> 24u) & 0xFFu));
}

// Writes a minimal valid 16 kHz mono PCM16 WAV file (0.25 s 440 Hz tone).
void write_test_wav(const std::string &path) {
    constexpr uint32_t num_samples = 4000;
    constexpr uint32_t data_bytes = num_samples * 2;
    std::vector<uint8_t> wav;
    wav.reserve(44 + data_bytes);
    const auto push_tag = [&](const char tag[4]) { wav.insert(wav.end(), tag, tag + 4); };
    push_tag("RIFF");
    write_le32(wav, 36 + data_bytes);
    push_tag("WAVE");
    push_tag("fmt ");
    write_le32(wav, 16);
    write_le16(wav, 1);     // PCM
    write_le16(wav, 1);     // mono
    write_le32(wav, 16000); // sample rate
    write_le32(wav, 32000); // byte rate
    write_le16(wav, 2);     // block align
    write_le16(wav, 16);    // bits per sample
    push_tag("data");
    write_le32(wav, data_bytes);
    for (uint32_t i = 0; i < num_samples; ++i) {
        const double s = 0.25 * std::sin(2.0 * 3.141592653589793 * 440.0 * double(i) / 16000.0);
        const int16_t pcm = static_cast<int16_t>(s * 32767.0);
        write_le16(wav, static_cast<uint16_t>(pcm));
    }
    std::ofstream out(path, std::ios::binary);
    out.write(reinterpret_cast<const char *>(wav.data()), static_cast<std::streamsize>(wav.size()));
    if (!out)
        std::abort();
}

int raw_connect(const std::string &path) {
    sockaddr_un a{};
    a.sun_family = AF_UNIX;
    path.copy(a.sun_path, sizeof a.sun_path - 1);
    const int fd = socket(AF_UNIX, SOCK_STREAM, 0);
    if (fd < 0 || connect(fd, reinterpret_cast<const sockaddr *>(&a), sizeof a) != 0)
        std::abort();
    return fd;
}

class GatedTranscriber final : public Transcriber {
  public:
    std::atomic<bool> hold_next{false};
    std::atomic<int> calls{0};
    std::atomic<int> vocab_reloads{0};
    std::atomic<int> trim_calls{0};
    std::atomic<size_t> next_exact_window_hits{0};
    std::chrono::milliseconds hold_timeout{400};
    WakeSignal entered;
    WakeSignal release;

    const char *encoder_device() const override { return "test"; }
    void set_vocab(const std::string &) override { vocab_reloads.fetch_add(1, std::memory_order_relaxed); }
    void trim_idle_scratch() override { trim_calls.fetch_add(1, std::memory_order_acq_rel); }

  protected:
    std::string transcribe(const float *, size_t, Language) override {
        calls.fetch_add(1, std::memory_order_acq_rel);
        timing_.exact_window_hits = next_exact_window_hits.load(std::memory_order_acquire);
        if (hold_next.exchange(false, std::memory_order_acq_rel)) {
            entered.signal();
            (void)release.wait_until(Clock::now() + hold_timeout);
        }
        return "hello from test";
    }
};
} // namespace

int main() {
    char dir_template[] = "/tmp/ane-dictate-daemon-test.XXXXXX";
    const char *const made = mkdtemp(dir_template);
    if (!made)
        std::abort();
    const std::string dir = made;
    const std::string sock_path = dir + "/d.sock";
    const std::string wav_path = dir + "/sample.wav";
    write_test_wav(wav_path);

    GatedTranscriber model;
    WakeSignal server_ready;
    std::atomic<int> server_kq{-1};
    std::atomic<uintptr_t> shutdown_ident{0};

    ServeOptions opts{};
    opts.backend = Backend::cohere_coreml;
    opts.precision = Precision::q4;
    opts.socket = sock_path;
    opts.language = Language::en;
    opts.hotkeys = false;
    opts.idle_trim_ms = 40;

    std::thread server_thread([&] {
        serve_with_transcriber(model, opts, [&](int kq_fd, uintptr_t shut_id) {
            server_kq.store(kq_fd, std::memory_order_release);
            shutdown_ident.store(shut_id, std::memory_order_release);
            server_ready.signal();
        });
    });

    check(server_ready.wait_until(Clock::now() + std::chrono::seconds(2)), "daemon started and signaled ready");

    // 1. Head-of-line non-blocking check: while a slow TRANSCRIBE is mid-inference on EngineActor,
    //    STATUS, TRACE, and ABORT must all complete in < 10 ms (and never wait on inference).
    {
        model.hold_next.store(true, std::memory_order_release);
        const Fd slow_client(raw_connect(sock_path));
        write_all(slow_client.get(), "TRANSCRIBE " + wav_path + " en\n");
        check(model.entered.wait_until(Clock::now() + std::chrono::seconds(2)),
              "slow TRANSCRIBE entered EngineActor inference");

        const auto t_status = Clock::now();
        const auto status_reply = request(sock_path, "STATUS");
        const auto status_ms = std::chrono::duration_cast<std::chrono::milliseconds>(Clock::now() - t_status).count();
        check(status_reply && status_reply->rfind("OK idle", 0) == 0, "STATUS returned OK idle during inference");
        if (status_ms >= 10)
            std::fprintf(stderr, "  STATUS latency during slow inference: %lld ms (expected < 10 ms)\n",
                         static_cast<long long>(status_ms));
        check(status_ms < 10, "STATUS completed in < 10 ms during slow inference");

        const auto t_trace = Clock::now();
        const auto trace_reply = request(sock_path, "TRACE");
        const auto trace_ms = std::chrono::duration_cast<std::chrono::milliseconds>(Clock::now() - t_trace).count();
        check(trace_reply && trace_reply->rfind("OK {", 0) == 0 &&
                  trace_reply->find("\"schema_version\": 1") != std::string::npos,
              "TRACE returned valid JSON during inference");
        if (trace_ms >= 10)
            std::fprintf(stderr, "  TRACE latency during slow inference: %lld ms (expected < 10 ms)\n",
                         static_cast<long long>(trace_ms));
        check(trace_ms < 10, "TRACE completed in < 10 ms during slow inference");

        const auto t_abort = Clock::now();
        const auto abort_reply = request(sock_path, "ABORT");
        const auto abort_ms = std::chrono::duration_cast<std::chrono::milliseconds>(Clock::now() - t_abort).count();
        check(abort_reply && *abort_reply == "OK", "ABORT returned OK during inference");
        if (abort_ms >= 10)
            std::fprintf(stderr, "  ABORT latency during slow inference: %lld ms (expected < 10 ms)\n",
                         static_cast<long long>(abort_ms));
        check(abort_ms < 10, "ABORT completed in < 10 ms during slow inference");

        // 2. Bounded SocketCall pool (cap 4): slow_client holds slot 1; open 3 more TRANSCRIBE clients (slots 2..4),
        //    then verify a 5th concurrent TRANSCRIBE fails fast with "ERR busy" (< 10 ms) while STATUS still works.
        std::array<Fd, 3> queued{Fd(raw_connect(sock_path)), Fd(raw_connect(sock_path)), Fd(raw_connect(sock_path))};
        for (const Fd &c : queued)
            write_all(c.get(), "TRANSCRIBE " + wav_path + " en\n");
        // Give the reactor one brief slice + STATUS round-trip so all 3 lines are read and submitted.
        std::this_thread::sleep_for(std::chrono::milliseconds(5));
        const auto mid_status = request(sock_path, "STATUS");
        check(mid_status && mid_status->rfind("OK idle", 0) == 0, "STATUS succeeds while all 4 async slots are full");

        const auto t_busy = Clock::now();
        const auto busy_reply = request(sock_path, "TRANSCRIBE " + wav_path + " en");
        const auto busy_ms = std::chrono::duration_cast<std::chrono::milliseconds>(Clock::now() - t_busy).count();
        check(busy_reply && *busy_reply == "ERR busy", "5th concurrent async request fails fast with ERR busy");
        check(busy_ms < 10, "ERR busy returned in < 10 ms");

        // Release inference gate; all 4 accepted clients must receive their completed replies.
        model.release.signal();
        const auto slow_reply = read_line(slow_client.get(), max_reply, Clock::now() + std::chrono::seconds(2));
        check(slow_reply && *slow_reply == "OK hello from test", "slow TRANSCRIBE completed after release");
        for (size_t i = 0; i < queued.size(); ++i) {
            const auto r = read_line(queued[i].get(), max_reply, Clock::now() + std::chrono::seconds(2));
            check(r && *r == "OK hello from test", "queued TRANSCRIBE completed after release");
        }
    }

    // 3. Pending client disconnect safety + zero slot leaks: disconnect a queued client before completion,
    //    then confirm all 4 slots can be filled and drained again cleanly.
    {
        const int before_calls = model.calls.load(std::memory_order_acquire);
        model.hold_next.store(true, std::memory_order_release);
        const Fd holder(raw_connect(sock_path));
        write_all(holder.get(), "TRANSCRIBE " + wav_path + " en\n");
        check(model.entered.wait_until(Clock::now() + std::chrono::seconds(2)),
              "disconnect test holder entered inference");
        {
            const Fd vanishing(raw_connect(sock_path));
            write_all(vanishing.get(), "TRANSCRIBE " + wav_path + " en\n");
            std::this_thread::sleep_for(std::chrono::milliseconds(5));
            (void)request(sock_path, "STATUS");
        } // vanishing client closes while pending
        model.release.signal();
        const auto holder_reply = read_line(holder.get(), max_reply, Clock::now() + std::chrono::seconds(2));
        check(holder_reply && *holder_reply == "OK hello from test", "holder completed despite sibling disconnect");
        const auto wait_deadline = Clock::now() + std::chrono::seconds(2);
        while (model.calls.load(std::memory_order_acquire) < before_calls + 2 && Clock::now() < wait_deadline)
            std::this_thread::sleep_for(std::chrono::milliseconds(2));
        check(model.calls.load(std::memory_order_acquire) >= before_calls + 2, "vanished job finished on actor");
        std::this_thread::sleep_for(std::chrono::milliseconds(5));

        // Refill all 4 slots to prove the vanished client's slot was reclaimed.
        model.hold_next.store(true, std::memory_order_release);
        std::array<Fd, 4> refill{Fd(raw_connect(sock_path)), Fd(raw_connect(sock_path)), Fd(raw_connect(sock_path)),
                                 Fd(raw_connect(sock_path))};
        write_all(refill[0].get(), "TRANSCRIBE " + wav_path + " en\n");
        check(model.entered.wait_until(Clock::now() + std::chrono::seconds(2)), "refill slot 0 entered inference");
        for (size_t i = 1; i < refill.size(); ++i)
            write_all(refill[i].get(), "TRANSCRIBE " + wav_path + " en\n");
        model.release.signal();
        for (size_t i = 0; i < refill.size(); ++i) {
            const auto r = read_line(refill[i].get(), max_reply, Clock::now() + std::chrono::seconds(2));
            check(r && *r == "OK hello from test", "reclaimed pool slot succeeded");
        }
    }

    // 4. Protocol compatibility: RELOAD_VOCAB, invalid path, unknown command, TRACE records asr_eval.
    {
        const auto reload = request(sock_path, "RELOAD_VOCAB");
        check(reload && *reload == "OK cleared", "RELOAD_VOCAB empty returns OK cleared");
        check(model.vocab_reloads.load(std::memory_order_relaxed) == 1, "RELOAD_VOCAB invoked transcriber");

        const auto bad_path = request(sock_path, "TRANSCRIBE relative.wav");
        check(bad_path && bad_path->rfind("ERR ", 0) == 0, "relative TRANSCRIBE path returns ERR");

        const auto missing_file = request(sock_path, "TRANSCRIBE /nonexistent/ane-dictate-missing.wav");
        check(missing_file && missing_file->rfind("ERR ", 0) == 0, "missing WAV path returns ERR");

        const auto unknown = request(sock_path, "NO_SUCH_CMD");
        check(unknown && unknown->rfind("ERR unknown command", 0) == 0, "unknown command returns ERR");

        const auto trace = request(sock_path, "TRACE");
        check(trace && trace->find("\"asr_eval\"") != std::string::npos, "TRACE records completed asr_eval events");

        const auto peer_status = request_with_peer(sock_path, "STATUS");
        check(peer_status && peer_status->reply.rfind("OK idle", 0) == 0 && peer_status->peer_pid == getpid(),
              "request_with_peer resolves kernel-authenticated LOCAL_PEERPID of listening daemon");
    }

    // 4b. P0.1 over real serve_with_transcriber (no mock recorder): START followed by ABORT while EngineActor is
    //     gated inside GatedTranscriber must reject START with "ERR aborted" instead of starting the microphone.
    {
        model.hold_next.store(true, std::memory_order_release);
        const Fd holder(raw_connect(sock_path));
        write_all(holder.get(), "TRANSCRIBE " + wav_path + " en\n");
        check(model.entered.wait_until(Clock::now() + std::chrono::seconds(2)),
              "real daemon P0.1 holder entered inference");

        const Fd start_client(raw_connect(sock_path));
        write_all(start_client.get(), "START\n");
        std::this_thread::sleep_for(std::chrono::milliseconds(5));
        (void)request(sock_path, "STATUS");

        const auto ab_reply = request(sock_path, "ABORT");
        check(ab_reply && *ab_reply == "OK", "ABORT replies OK while START is queued");
        const auto mid_st = request(sock_path, "STATUS");
        check(mid_st && mid_st->rfind("OK idle (abort_requested)", 0) == 0,
              "STATUS reports OK idle (abort_requested) when idle with pending abort");

        model.release.signal();
        const auto holder_r = read_line(holder.get(), max_reply, Clock::now() + std::chrono::seconds(2));
        check(holder_r && *holder_r == "OK hello from test", "holder completed");
        const auto start_r = read_line(start_client.get(), max_reply, Clock::now() + std::chrono::seconds(2));
        check(start_r && *start_r == "ERR aborted",
              "START superseded by ABORT is rejected without touching hardware recorder");
        const auto after_st = request(sock_path, "STATUS");
        check(after_st && *after_st == "OK idle", "STATUS clears abort_requested once actor handles abort");
    }

    // 4c. Idle scratch reclamation: after a TRANSCRIBE and quiet idle_trim_ms window, EngineActor trims scratch
    //     exactly once, parks in unbounded wake_->wait() (zero repeated wakeups), and serves subsequent inference.
    {
        // Let any in-flight idle trim from 4b settle first, then trigger a fresh dirty -> idle cycle.
        std::this_thread::sleep_for(std::chrono::milliseconds(60));
        const int before_trims = model.trim_calls.load(std::memory_order_acquire);
        const auto pre_trim = request(sock_path, "TRANSCRIBE " + wav_path + " en");
        check(pre_trim && *pre_trim == "OK hello from test", "TRANSCRIBE dirties scratch before idle trim check");
        const auto trim_dl = Clock::now() + std::chrono::milliseconds(600);
        while (model.trim_calls.load(std::memory_order_acquire) <= before_trims && Clock::now() < trim_dl)
            std::this_thread::sleep_for(std::chrono::milliseconds(2));
        const int after_first = model.trim_calls.load(std::memory_order_acquire);
        check(after_first == before_trims + 1, "EngineActor trimmed idle ASR scratch after quiet window");
        std::this_thread::sleep_for(std::chrono::milliseconds(100));
        check(model.trim_calls.load(std::memory_order_acquire) == after_first,
              "EngineActor parks cleanly after idle scratch trim without repeated wakeups");
        const auto post_trim = request(sock_path, "TRANSCRIBE " + wav_path + " en");
        check(post_trim && *post_trim == "OK hello from test", "TRANSCRIBE succeeds cleanly after idle scratch trim");

        // 4d. P0.6: Daemon logs exact_window_hits on stderr while keeping TRANSCRIBE reply wire-compatible.
        model.next_exact_window_hits.store(3, std::memory_order_release);
        int err_pipe[2] = {-1, -1};
        check(pipe(err_pipe) == 0, "create stderr capture pipe for exact_window_hits check");
        const int saved_stderr = dup(STDERR_FILENO);
        std::fflush(stderr);
        check(saved_stderr >= 0 && dup2(err_pipe[1], STDERR_FILENO) >= 0, "redirect stderr for exact_window_hits");
        close(err_pipe[1]);
        const auto hits_reply = request(sock_path, "TRANSCRIBE " + wav_path + " en");
        std::fflush(stderr);
        check(dup2(saved_stderr, STDERR_FILENO) >= 0, "restore stderr after exact_window_hits check");
        close(saved_stderr);
        std::string stderr_log;
        char buf[512];
        ssize_t nread = 0;
        while ((nread = read(err_pipe[0], buf, sizeof(buf))) > 0)
            stderr_log.append(buf, static_cast<size_t>(nread));
        close(err_pipe[0]);
        model.next_exact_window_hits.store(0, std::memory_order_release);
        check(hits_reply && *hits_reply == "OK hello from test",
              "TRANSCRIBE reply remains wire-compatible when exact_window_hits > 0");
        check(stderr_log.find("exact_window_hits 3)") != std::string::npos,
              "daemon stderr timing line reports exact_window_hits");
    }

    // 5. Clean shutdown via EVFILT_USER.
    {
        const auto t_shut = Clock::now();
        struct kevent trig {};
        EV_SET(&trig, shutdown_ident.load(std::memory_order_acquire), EVFILT_USER, 0, NOTE_TRIGGER, 0, nullptr);
        check(kevent(server_kq.load(std::memory_order_acquire), &trig, 1, nullptr, 0, nullptr) == 0,
              "trigger daemon EVFILT_USER shutdown");
        server_thread.join();
        const auto shut_ms = std::chrono::duration_cast<std::chrono::milliseconds>(Clock::now() - t_shut).count();
        check(shut_ms < 200, "daemon exited promptly on shutdown signal");
    }

    // 6. Deterministic P0.1 + P1.11 eternal-law suite on real ClientReactor/EngineActor/Daemon with TestRecorder.
    {
        struct TestRecorder {
            std::shared_ptr<WakeSignal> wake = std::make_shared<WakeSignal>();
            SpscSampleRing ring;
            SampleWindow samples;
            std::atomic<Recorder::CaptureState> state{Recorder::CaptureState::stopped};
            std::atomic<size_t> produced{0};
            std::atomic<size_t> recorded_total{0};
            std::atomic<int> start_count{0};
            std::atomic<int> stop_count{0};
            std::atomic<int> abort_count{0};
            std::atomic<bool> hold_abort{false};
            std::atomic<bool> force_timeout{false};
            WakeSignal abort_entered;
            WakeSignal abort_release;

            void push_samples(const float *data, size_t n) {
                size_t off = 0;
                while (off < n) {
                    const size_t k = ring.push(data + off, n - off);
                    off += k;
                    if (k > 0) {
                        produced.fetch_add(k, std::memory_order_release);
                        wake->signal();
                    } else {
                        std::this_thread::yield();
                    }
                }
            }

            bool on_op(RecorderOp cmd, SampleWindow::Mode mode, size_t arg, Recorder::AudioSlice *out_slice,
                       std::vector<float> *out_samples, size_t *out_count, Recorder::CaptureState *out_state) {
                switch (cmd) {
                case RecorderOp::start:
                    if (state.load(std::memory_order_acquire) != Recorder::CaptureState::stopped)
                        return false;
                    ring.discard_all();
                    samples.reset(mode, mode == SampleWindow::Mode::sliding_window ? audio::window_cap_samples : 0);
                    produced.store(0, std::memory_order_release);
                    state.store(Recorder::CaptureState::running, std::memory_order_release);
                    start_count.fetch_add(1, std::memory_order_relaxed);
                    return true;
                case RecorderOp::stop:
                    if (state.load(std::memory_order_acquire) != Recorder::CaptureState::running)
                        return false;
                    (void)ring.drain(samples);
                    *out_samples = samples.take_from(0);
                    recorded_total.store(out_samples->size(), std::memory_order_release);
                    ring.discard_all();
                    state.store(Recorder::CaptureState::stopped, std::memory_order_release);
                    stop_count.fetch_add(1, std::memory_order_relaxed);
                    return true;
                case RecorderOp::abort:
                    if (hold_abort.exchange(false, std::memory_order_acq_rel)) {
                        abort_entered.signal();
                        (void)abort_release.wait_until(Clock::now() + std::chrono::seconds(2));
                    }
                    ring.discard_all();
                    (void)samples.take_from(0);
                    state.store(Recorder::CaptureState::stopped, std::memory_order_release);
                    abort_count.fetch_add(1, std::memory_order_relaxed);
                    wake->signal();
                    return true;
                case RecorderOp::slice_from:
                    (void)ring.drain(samples);
                    *out_slice = {samples.snapshot(arg), std::max(arg, samples.base()), samples.end()};
                    return true;
                case RecorderOp::dropped_samples:
                    *out_count = ring.dropped();
                    return true;
                case RecorderOp::recovery_count:
                    *out_count = 0;
                    return true;
                case RecorderOp::capture_state:
                    *out_state = state.load(std::memory_order_acquire);
                    return true;
                case RecorderOp::freeze_slice_from:
                case RecorderOp::finish_stop:
                case RecorderOp::discard_before:
                case RecorderOp::peak_milli:
                    return true;
                }
                return true;
            }

            Recorder::Wake on_wait_for(size_t until_sample, Clock::time_point deadline,
                                       const std::function<bool()> &interrupted) {
                if (force_timeout.exchange(false, std::memory_order_acq_rel))
                    return Recorder::Wake::timeout;
                for (;;) {
                    if (interrupted())
                        return Recorder::Wake::interrupted;
                    if (state.load(std::memory_order_acquire) != Recorder::CaptureState::running)
                        return Recorder::Wake::stopped;
                    if (produced.load(std::memory_order_acquire) >= until_sample)
                        return Recorder::Wake::audio;
                    if (Clock::now() >= deadline)
                        return Recorder::Wake::timeout;
                    (void)wake->wait_until(std::min(deadline, Clock::now() + std::chrono::milliseconds(5)));
                }
            }
        };

        const std::string test_sock = dir + "/test_rec.sock";
        TestRecorder rec;
        GatedTranscriber tmodel;
        std::atomic<bool> arm_empty_hook{false};
        std::atomic<bool> empty_hook_open{false};
        std::atomic<bool> empty_hook_entered_flag{false};
        WakeSignal empty_hook_entered;
        WakeSignal empty_hook_release;
        WakeSignal tready;
        std::atomic<int> tkq{-1};
        std::atomic<uintptr_t> tshut{0};

        auto pause_actor_at_empty_cut = [&](const char *trigger_cmd) -> bool {
            empty_hook_entered_flag.store(false, std::memory_order_release);
            empty_hook_open.store(false, std::memory_order_release);
            arm_empty_hook.store(true, std::memory_order_release);
            const auto r = request(test_sock, trigger_cmd);
            if (!r)
                return false;
            const auto dl = Clock::now() + std::chrono::seconds(2);
            while (!empty_hook_entered_flag.load(std::memory_order_acquire) && Clock::now() < dl) {
                (void)empty_hook_entered.wait_until(dl);
            }
            return empty_hook_entered_flag.load(std::memory_order_acquire);
        };
        auto resume_actor_from_empty_cut = [&] {
            empty_hook_open.store(true, std::memory_order_release);
            empty_hook_release.signal();
        };

        ServeOptions topts{};
        topts.backend = Backend::cohere_coreml;
        topts.precision = Precision::q4;
        topts.socket = test_sock;
        topts.language = Language::en;
        topts.hotkeys = false;

        std::thread tserver([&] {
            dictate::detail::serve_for_test(
                tmodel, topts, rec.wake,
                [&](int kq_fd, uintptr_t shut_id) {
                    tkq.store(kq_fd, std::memory_order_release);
                    tshut.store(shut_id, std::memory_order_release);
                    tready.signal();
                },
                [&] {
                    if (arm_empty_hook.exchange(false, std::memory_order_acq_rel)) {
                        empty_hook_entered_flag.store(true, std::memory_order_release);
                        empty_hook_entered.signal();
                        const auto dl = Clock::now() + std::chrono::seconds(2);
                        while (!empty_hook_open.load(std::memory_order_acquire) && Clock::now() < dl) {
                            (void)empty_hook_release.wait_until(dl);
                        }
                    }
                },
                [&](RecorderOp cmd, SampleWindow::Mode mode, size_t arg, Recorder::AudioSlice *sl,
                    std::vector<float> *smp, size_t *cnt, Recorder::CaptureState *st) {
                    return rec.on_op(cmd, mode, arg, sl, smp, cnt, st);
                },
                [&](size_t until, Clock::time_point dl, const std::function<bool()> &intr) {
                    return rec.on_wait_for(until, dl, intr);
                });
        });
        check(tready.wait_until(Clock::now() + std::chrono::seconds(2)), "test-recorder daemon ready");
        // Ensure EngineActor has completed its startup drain_socket_calls() and is parked in wake_->wait().
        check(*request(test_sock, "RELOAD_VOCAB") == "OK cleared", "warm-up actor loop before armed empty-cut tests");

        // 6a. P0.1 Exact empty-queue-cut race: pause right after try_pop() returns false, submit START then ABORT,
        //     resume actor -> START must reply "ERR aborted", start_count == 0, and recorder remains stopped.
        {
            check(pause_actor_at_empty_cut("RELOAD_VOCAB"), "EngineActor paused at empty submit_queue_ cut");

            const Fd start_c(raw_connect(test_sock));
            write_all(start_c.get(), "START\n");
            std::this_thread::sleep_for(std::chrono::milliseconds(5));
            (void)request(test_sock, "STATUS");
            check(*request(test_sock, "ABORT") == "OK", "ABORT succeeds immediately at empty cut");

            resume_actor_from_empty_cut();
            const auto start_r = read_line(start_c.get(), max_reply, Clock::now() + std::chrono::seconds(2));
            check(start_r && *start_r == "ERR aborted", "empty-cut START superseded by ABORT returns ERR aborted");
            check(rec.start_count.load() == 0 && rec.state.load() == Recorder::CaptureState::stopped,
                  "empty-cut ABORT prevented any microphone start effect");
        }

        // 6b. P0.1 ABORT boundary & causal superseding across intervening STOP (`recording; ABORT; STOP; ABORT -> ERR aborted`).
        {
            check(pause_actor_at_empty_cut("START"), "START enters recording and EngineActor pauses while recording");
            check(*request(test_sock, "ABORT") == "OK", "first ABORT replies OK");

            const Fd stop_c(raw_connect(test_sock));
            write_all(stop_c.get(), "STOP\n");
            std::this_thread::sleep_for(std::chrono::milliseconds(5));
            const auto st_mid = request(test_sock, "STATUS");
            check(st_mid && st_mid->rfind("OK recording (abort_requested)", 0) == 0,
                  "STATUS reports OK recording (abort_requested) while actor still physically recording");
            check(*request(test_sock, "ABORT") == "OK", "second ABORT replies OK");

            resume_actor_from_empty_cut();
            const auto stop_r = read_line(stop_c.get(), max_reply, Clock::now() + std::chrono::seconds(2));
            check(stop_r && *stop_r == "ERR aborted",
                  "intervening STOP superseded by second ABORT returns ERR aborted");
            check(rec.stop_count.load() == 0 && rec.state.load() == Recorder::CaptureState::stopped,
                  "STOP superseded by ABORT did not run stop()");
            check(*request(test_sock, "STATUS") == "OK idle", "STATUS reports OK idle after abort finishes");
        }

        // 6c. P0.1 STATUS distinguishes abort_requested while physically tearing down recorder vs physically stopped.
        {
            check(*request(test_sock, "START") == "OK", "START for physical abort status check");
            rec.hold_abort.store(true, std::memory_order_release);
            check(*request(test_sock, "ABORT") == "OK", "ABORT returns immediately before teardown finishes");
            check(rec.abort_entered.wait_until(Clock::now() + std::chrono::seconds(2)),
                  "actor entered physical recorder abort");
            const auto st_teardown = request(test_sock, "STATUS");
            check(st_teardown && st_teardown->rfind("OK recording (abort_requested)", 0) == 0,
                  "STATUS never claims idle while recorder teardown is still active");
            rec.abort_release.signal();
            const auto wait_idle = Clock::now() + std::chrono::seconds(2);
            std::optional<std::string> st_done;
            while (Clock::now() < wait_idle) {
                st_done = request(test_sock, "STATUS");
                if (st_done && *st_done == "OK idle")
                    break;
                std::this_thread::sleep_for(std::chrono::milliseconds(2));
            }
            check(st_done && *st_done == "OK idle", "STATUS reports OK idle once physically stopped");
        }

        // 6d. P0.1 permutation sweep over all 30 unique permutations of {START, STOP, ABORT, START, ABORT}
        //     across actor drain boundaries: verify zero START after newer ABORT and STOP boundary preservation.
        {
            enum class Cmd : uint8_t { start, stop, abort };
            std::array<Cmd, 5> seq = {Cmd::start, Cmd::start, Cmd::stop, Cmd::abort, Cmd::abort};
            // Sort by underlying uint8_t so std::next_permutation visits all 30 unique sequences.
            std::sort(seq.begin(), seq.end(),
                      [](Cmd a, Cmd b) { return static_cast<uint8_t>(a) < static_cast<uint8_t>(b); });
            bool all_perms_ok = true;
            do {
                const int starts_before = rec.start_count.load();
                const int stops_before = rec.stop_count.load();
                if (!pause_actor_at_empty_cut("RELOAD_VOCAB")) {
                    all_perms_ok = false;
                    break;
                }
                struct Pending {
                    Cmd cmd;
                    Fd fd;
                };
                std::vector<Pending> pendings;
                bool saw_abort_after_last_start = false;
                int last_start_pos = -1;
                int last_abort_pos = -1;
                for (int i = 0; i < 5; ++i) {
                    if (seq[size_t(i)] == Cmd::start)
                        last_start_pos = i;
                    if (seq[size_t(i)] == Cmd::abort)
                        last_abort_pos = i;
                }
                saw_abort_after_last_start = (last_abort_pos > last_start_pos);

                for (int i = 0; i < 5; ++i) {
                    if (seq[size_t(i)] == Cmd::abort) {
                        (void)request(test_sock, "ABORT");
                    } else {
                        Fd c(raw_connect(test_sock));
                        write_all(c.get(), seq[size_t(i)] == Cmd::start ? "START\n" : "STOP\n");
                        pendings.push_back({seq[size_t(i)], std::move(c)});
                        // Ensure reactor reads and assigns monotonic seq/watermark in exact loop order.
                        std::this_thread::sleep_for(std::chrono::milliseconds(2));
                        (void)request(test_sock, "STATUS");
                    }
                }
                resume_actor_from_empty_cut();
                std::vector<std::string> async_replies;
                for (const auto &p : pendings) {
                    const auto r = read_line(p.fd.get(), max_reply, Clock::now() + std::chrono::seconds(2));
                    if (!r)
                        all_perms_ok = false;
                    else
                        async_replies.push_back(*r);
                }
                // Check exact reference expectations for any sequence ending after ABORT vs trailing START/STOP:
                int async_idx = 0;
                DaemonSessionFSM ref_fsm;
                for (int i = 0; i < 5; ++i) {
                    if (seq[size_t(i)] == Cmd::abort) {
                        (void)ref_fsm.transition(SessionEvent::abort);
                        continue;
                    }
                    const std::string &got = async_replies[size_t(async_idx++)];
                    const bool newer_abort_exists = last_abort_pos > i;
                    if (newer_abort_exists) {
                        if (got != "ERR aborted")
                            all_perms_ok = false;
                    } else if (seq[size_t(i)] == Cmd::start) {
                        const auto fx = ref_fsm.transition(SessionEvent::socket_start);
                        if (fx.accepted ? (got != "OK") : (got.rfind("ERR ", 0) != 0))
                            all_perms_ok = false;
                    } else {
                        const auto fx = ref_fsm.transition(SessionEvent::socket_stop);
                        if (fx.accepted ? (got.rfind("OK", 0) != 0) : (got != "ERR not recording"))
                            all_perms_ok = false;
                    }
                }
                if (saw_abort_after_last_start && rec.state.load() != Recorder::CaptureState::stopped) {
                    std::fprintf(stderr, "  perm failed state check: seq=%d%d%d%d%d\n", int(seq[0]), int(seq[1]),
                                 int(seq[2]), int(seq[3]), int(seq[4]));
                    all_perms_ok = false;
                }
                if (last_abort_pos > last_start_pos &&
                    (rec.start_count.load() != starts_before || rec.stop_count.load() != stops_before)) {
                    std::fprintf(stderr, "  perm failed count check: seq=%d%d%d%d%d ds=%d dst=%d\n", int(seq[0]),
                                 int(seq[1]), int(seq[2]), int(seq[3]), int(seq[4]),
                                 rec.start_count.load() - starts_before, rec.stop_count.load() - stops_before);
                    all_perms_ok = false;
                }
                (void)request(test_sock, "ABORT");
                const auto idle_dl = Clock::now() + std::chrono::seconds(2);
                while (Clock::now() < idle_dl) {
                    const auto st = request(test_sock, "STATUS");
                    if (st && *st == "OK idle")
                        break;
                    std::this_thread::sleep_for(std::chrono::milliseconds(1));
                }
            } while (std::next_permutation(seq.begin(), seq.end(), [](Cmd a, Cmd b) {
                return static_cast<uint8_t>(a) < static_cast<uint8_t>(b);
            }));
            check(all_perms_ok, "all 30 START/STOP/ABORT/START/ABORT permutations match serialized abort-superseded FSM");
        }

        // 6e. P1.11: Reject TRANSCRIBE & RELOAD_VOCAB while recording active, and sustain >4.096s audio (72000
        //     samples > 65536 ring) under continuous control flood with 0 dropped samples.
        {
            const int calls_before = tmodel.calls.load(std::memory_order_acquire);
            tmodel.hold_timeout = std::chrono::milliseconds(5000);
            check(*request(test_sock, "START") == "OK", "START for P1.11 busy + sustained flood test");

            const auto t_rej = Clock::now();
            const auto tr_busy = request(test_sock, "TRANSCRIBE " + wav_path + " en");
            const auto rej_ms = std::chrono::duration_cast<std::chrono::milliseconds>(Clock::now() - t_rej).count();
            check(tr_busy && *tr_busy == "ERR busy: recording in progress" && rej_ms < 15,
                  "TRANSCRIBE during active recording rejects immediately with ERR busy");
            const auto rv_busy = request(test_sock, "RELOAD_VOCAB");
            check(rv_busy && *rv_busy == "ERR busy: recording in progress",
                  "RELOAD_VOCAB during active recording rejects immediately with ERR busy");
            check(tmodel.calls.load(std::memory_order_acquire) == calls_before,
                  "rejected TRANSCRIBE never entered slow inference");

            constexpr size_t kTotalAudio = 72000; // 4.5 s at 16 kHz (> 65536 ring capacity!)
            std::atomic<bool> producer_done{false};
            std::thread audio_producer([&] {
                std::vector<float> chunk(1200);
                for (size_t i = 0; i < chunk.size(); ++i)
                    chunk[i] = (i & 1u) ? 0.25f : -0.25f;
                for (size_t sent = 0; sent < kTotalAudio; sent += chunk.size()) {
                    rec.push_samples(chunk.data(), chunk.size());
                    std::this_thread::sleep_for(std::chrono::milliseconds(1));
                }
                producer_done.store(true, std::memory_order_release);
            });

            int flood_ok = 0;
            while (!producer_done.load(std::memory_order_acquire) || flood_ok < 60) {
                const auto r1 = request(test_sock, "TRANSCRIBE " + wav_path + " en");
                const auto r2 = request(test_sock, "START");
                if (r1 && r1->rfind("ERR ", 0) == 0 && r2 && r2->rfind("ERR ", 0) == 0)
                    ++flood_ok;
            }
            audio_producer.join();
            check(flood_ok >= 60, "sustained control flood served without blocking");

            const auto stop_r = request(test_sock, "STOP");
            check(stop_r && *stop_r == "OK hello from test", "STOP transcribes lossless recording after flood");
            check(rec.recorded_total.load() == kTotalAudio && rec.ring.dropped() == 0,
                  "recorded_samples == produced_samples (72000 > 65536) with 0 dropped samples");
        }

        // 6f. Flow 2: Causal ABORT uniformly supersedes queued STOP and TRANSCRIBE, while STOP after ABORT still
        //     sees the abort boundary and returns "ERR not recording".
        {
            const int stops_before = rec.stop_count.load();
            check(pause_actor_at_empty_cut("START"), "START enters recording before queued STOP+ABORT");
            const Fd stop_c(raw_connect(test_sock));
            write_all(stop_c.get(), "STOP\n");
            std::this_thread::sleep_for(std::chrono::milliseconds(5));
            (void)request(test_sock, "STATUS");
            check(*request(test_sock, "ABORT") == "OK", "ABORT after queued STOP succeeds immediately");
            resume_actor_from_empty_cut();
            const auto stop_r = read_line(stop_c.get(), max_reply, Clock::now() + std::chrono::seconds(2));
            check(stop_r && *stop_r == "ERR aborted", "queued STOP superseded by ABORT returns ERR aborted");
            check(rec.stop_count.load() == stops_before && rec.state.load() == Recorder::CaptureState::stopped,
                  "queued STOP superseded by ABORT never runs stop()");

            // Full 4-slot pool saturation + ABORT: physical recorder teardown must happen-before the very first
            // superseded client observes "ERR aborted" on its socket.
            check(pause_actor_at_empty_cut("START"), "START enters recording before 4-slot saturated ABORT");
            std::array<Fd, 4> sat{Fd(raw_connect(test_sock)), Fd(raw_connect(test_sock)), Fd(raw_connect(test_sock)),
                                  Fd(raw_connect(test_sock))};
            write_all(sat[0].get(), "STOP\n");
            write_all(sat[1].get(), "TRANSCRIBE " + wav_path + " en\n");
            write_all(sat[2].get(), "START\n");
            write_all(sat[3].get(), "STOP\n");
            std::this_thread::sleep_for(std::chrono::milliseconds(5));
            (void)request(test_sock, "STATUS");
            check(*request(test_sock, "ABORT") == "OK", "ABORT succeeds while all 4 pool slots are queued");
            resume_actor_from_empty_cut();
            const auto first_sat_r = read_line(sat[0].get(), max_reply, Clock::now() + std::chrono::seconds(2));
            const auto state_at_first_reply = rec.state.load(std::memory_order_acquire);
            check(first_sat_r && *first_sat_r == "ERR aborted" &&
                      state_at_first_reply == Recorder::CaptureState::stopped &&
                      rec.stop_count.load() == stops_before,
                  "physical recorder abort happens-before first ERR aborted reply under 4-slot saturation");
            for (size_t i = 1; i < sat.size(); ++i) {
                const auto r = read_line(sat[i].get(), max_reply, Clock::now() + std::chrono::seconds(2));
                check(r && *r == "ERR aborted", "remaining saturated slots also return ERR aborted");
            }

            // Queued TRANSCRIBE superseded by ABORT must return ERR aborted without entering inference.
            const int calls_before = tmodel.calls.load(std::memory_order_acquire);
            check(pause_actor_at_empty_cut("RELOAD_VOCAB"), "pause actor before queued TRANSCRIBE+ABORT");
            const Fd tr_c(raw_connect(test_sock));
            write_all(tr_c.get(), "TRANSCRIBE " + wav_path + " en\n");
            std::this_thread::sleep_for(std::chrono::milliseconds(5));
            (void)request(test_sock, "STATUS");
            check(*request(test_sock, "ABORT") == "OK", "ABORT after queued TRANSCRIBE succeeds immediately");
            resume_actor_from_empty_cut();
            const auto tr_r = read_line(tr_c.get(), max_reply, Clock::now() + std::chrono::seconds(2));
            check(tr_r && *tr_r == "ERR aborted", "queued TRANSCRIBE superseded by ABORT returns ERR aborted");
            check(tmodel.calls.load(std::memory_order_acquire) == calls_before,
                  "superseded TRANSCRIBE never entered inference");

            // STOP arriving AFTER ABORT (no trailing ABORT) observes the abort boundary -> ERR not recording.
            check(pause_actor_at_empty_cut("START"), "START enters recording before ABORT+STOP");
            check(*request(test_sock, "ABORT") == "OK", "ABORT before STOP succeeds");
            const Fd stop_after(raw_connect(test_sock));
            write_all(stop_after.get(), "STOP\n");
            std::this_thread::sleep_for(std::chrono::milliseconds(5));
            (void)request(test_sock, "STATUS");
            resume_actor_from_empty_cut();
            const auto stop_after_r = read_line(stop_after.get(), max_reply, Clock::now() + std::chrono::seconds(2));
            check(stop_after_r && *stop_after_r == "ERR not recording",
                  "STOP arriving after ABORT returns ERR not recording");
        }

        // 6g. Flow 2: Recorder::Wake::timeout during socket_recording aborts cleanly and records mic_stalled.
        {
            const int aborts_before = rec.abort_count.load();
            rec.force_timeout.store(true, std::memory_order_release);
            check(*request(test_sock, "START") == "OK", "START enters socket_recording before simulated stall");
            const auto wait_idle = Clock::now() + std::chrono::seconds(2);
            std::optional<std::string> st;
            while (Clock::now() < wait_idle) {
                st = request(test_sock, "STATUS");
                if (st && *st == "OK idle")
                    break;
                std::this_thread::sleep_for(std::chrono::milliseconds(2));
            }
            check(st && *st == "OK idle" && rec.state.load() == Recorder::CaptureState::stopped &&
                      rec.abort_count.load() > aborts_before,
                  "socket_recording timeout aborts recorder and returns daemon to idle");
            const auto trace = request(test_sock, "TRACE");
            check(trace && trace->find("\"mic_stalled\"") != std::string::npos,
                  "socket_recording timeout records mic_stalled diagnostic");
        }

        struct kevent trig {};
        EV_SET(&trig, tshut.load(std::memory_order_acquire), EVFILT_USER, 0, NOTE_TRIGGER, 0, nullptr);
        check(kevent(tkq.load(std::memory_order_acquire), &trig, 1, nullptr, 0, nullptr) == 0,
              "trigger test-recorder EVFILT_USER shutdown");
        tserver.join();
        unlink((test_sock + ".lock").c_str());
    }

    // 7. Live dictation session resilience: upfront Accessibility pre-check on live_start, mid-session TCC grant
    //    flushing buffered commits (including composed emoji Backspace erase), and 5.0 s startup / route-recovery grace.
    {
        class LiveSeqTranscriber final : public Transcriber {
          public:
            std::atomic<int> pass_count{0};
            std::atomic<bool> finalize_phase{false};
            const char *encoder_device() const override { return "test"; }

          protected:
            std::string transcribe(const float *, size_t, Language) override { return ""; }
            std::vector<Word> transcribe_words(const float *, size_t n, Language) override {
                pass_count.fetch_add(1, std::memory_order_acq_rel);
                if (!finalize_phase.load(std::memory_order_acquire)) {
                    // Two consecutive speech ticks agree on "Wrong 🇵🇾." while holding "tail" back inside horizon.
                    return {
                        {"Wrong", 0, std::min<size_t>(2400, n), 0.99f},
                        {"\xf0\x9f\x87\xb5\xf0\x9f\x87\xbe.", std::min<size_t>(2400, n), std::min<size_t>(4800, n), 0.99f},
                        {"tail", std::min<size_t>(n > 1600 ? n - 1600 : 0, n), n, 0.80f},
                    };
                }
                // Finalize pass emits "Scratch that. Right text." after the committed "Wrong 🇵🇾.".
                return {
                    {"Wrong", 0, std::min<size_t>(2400, n), 0.99f},
                    {"\xf0\x9f\x87\xb5\xf0\x9f\x87\xbe.", std::min<size_t>(2400, n), std::min<size_t>(4800, n), 0.99f},
                    {"Scratch", std::min<size_t>(5200, n), std::min<size_t>(6800, n), 0.99f},
                    {"that.", std::min<size_t>(6800, n), std::min<size_t>(8400, n), 0.99f},
                    {"Right", std::min<size_t>(8800, n), std::min<size_t>(10400, n), 0.99f},
                    {"text.", std::min<size_t>(10400, n), n, 0.99f},
                };
            }
        };

        struct LiveTestRecorder {
            std::shared_ptr<WakeSignal> wake = std::make_shared<WakeSignal>();
            SpscSampleRing ring;
            SampleWindow samples;
            std::atomic<Recorder::CaptureState> state{Recorder::CaptureState::stopped};
            std::atomic<size_t> produced{0};
            std::atomic<size_t> recoveries{0};
            std::atomic<int64_t> first_wait_budget_ms{0};
            std::atomic<int64_t> steady_wait_budget_ms{0};
            std::atomic<int64_t> post_recovery_budget_ms{0};
            std::atomic<int> wait_calls{0};
            WakeSignal first_wait_entered;

            void push_tone(size_t count) {
                std::vector<float> buf(count);
                const size_t base = produced.load(std::memory_order_relaxed);
                for (size_t i = 0; i < count; ++i)
                    buf[i] = static_cast<float>(0.25 * std::sin(2.0 * 3.141592653589793 * 440.0 * double(base + i) / 16000.0));
                size_t off = 0;
                while (off < count) {
                    const size_t k = ring.push_sanitized(buf.data() + off, count - off);
                    off += k;
                    if (k > 0) {
                        produced.fetch_add(k, std::memory_order_release);
                        wake->signal();
                    }
                }
            }

            bool on_op(RecorderOp cmd, SampleWindow::Mode mode, size_t arg, Recorder::AudioSlice *out_slice,
                       std::vector<float> *, size_t *out_count, Recorder::CaptureState *out_state) {
                switch (cmd) {
                case RecorderOp::start:
                    ring.discard_all();
                    samples.reset(mode, mode == SampleWindow::Mode::sliding_window ? audio::window_cap_samples : 0);
                    produced.store(0, std::memory_order_release);
                    state.store(Recorder::CaptureState::running, std::memory_order_release);
                    return true;
                case RecorderOp::freeze_slice_from: {
                    (void)ring.drain(samples);
                    const size_t start = std::max(arg, samples.base());
                    const size_t end = samples.end();
                    *out_slice = {samples.take_from(arg), start, end};
                    state.store(Recorder::CaptureState::frozen, std::memory_order_release);
                    return true;
                }
                case RecorderOp::finish_stop:
                case RecorderOp::abort:
                    ring.discard_all();
                    (void)samples.take_from(0);
                    state.store(Recorder::CaptureState::stopped, std::memory_order_release);
                    wake->signal();
                    return true;
                case RecorderOp::slice_from:
                    (void)ring.drain(samples);
                    *out_slice = {samples.snapshot(arg), std::max(arg, samples.base()), samples.end()};
                    return true;
                case RecorderOp::discard_before:
                    samples.discard_before(arg);
                    return true;
                case RecorderOp::dropped_samples:
                    *out_count = ring.dropped();
                    return true;
                case RecorderOp::recovery_count:
                    *out_count = recoveries.load(std::memory_order_acquire);
                    return true;
                case RecorderOp::peak_milli:
                    *out_count = produced.load(std::memory_order_acquire) > 0 ? 250 : 0;
                    return true;
                case RecorderOp::capture_state:
                    *out_state = state.load(std::memory_order_acquire);
                    return true;
                case RecorderOp::stop:
                    return true;
                }
                return true;
            }

            Recorder::Wake on_wait_for(size_t until_sample, Clock::time_point deadline,
                                       const std::function<bool()> &interrupted) {
                const auto budget_ms =
                    std::chrono::duration_cast<std::chrono::milliseconds>(deadline - Clock::now()).count();
                const int call_idx = wait_calls.fetch_add(1, std::memory_order_acq_rel);
                if (call_idx == 0) {
                    first_wait_budget_ms.store(budget_ms, std::memory_order_release);
                    first_wait_entered.signal();
                } else if (recoveries.load(std::memory_order_acquire) == 0) {
                    steady_wait_budget_ms.store(budget_ms, std::memory_order_release);
                } else {
                    post_recovery_budget_ms.store(budget_ms, std::memory_order_release);
                }
                for (;;) {
                    if (interrupted())
                        return Recorder::Wake::interrupted;
                    if (state.load(std::memory_order_acquire) != Recorder::CaptureState::running)
                        return Recorder::Wake::stopped;
                    if (produced.load(std::memory_order_acquire) >= until_sample)
                        return Recorder::Wake::audio;
                    if (Clock::now() >= deadline)
                        return Recorder::Wake::timeout;
                    (void)wake->wait_until(std::min(deadline, Clock::now() + std::chrono::milliseconds(5)));
                }
            }
        };

        const std::string live_sock = dir + "/live_ax.sock";
        LiveSeqTranscriber lmodel;
        LiveTestRecorder lrec;
        std::atomic<bool> ax_ok{false};
        std::atomic<int> prompt_count{0};
        // Single-writer on EngineActor thread, read after session returns to idle (happens-before via STATUS == OK idle).
        std::string rendered_doc;
        std::atomic<size_t> last_erase_clusters{0};
        std::function<void(bool)> post_hotkey;
        std::function<void()> post_sleep;
        WakeSignal lready;
        std::atomic<int> lkq{-1};
        std::atomic<uintptr_t> lshut{0};

        ServeOptions lopts{};
        lopts.backend = Backend::cohere_coreml;
        lopts.precision = Precision::q4;
        lopts.socket = live_sock;
        lopts.language = Language::en;
        lopts.voice_commands = true;

        std::thread lserver([&] {
            dictate::detail::serve_for_test_live(
                lmodel, lopts, lrec.wake,
                [&](int kq_fd, uintptr_t shut_id) {
                    lkq.store(kq_fd, std::memory_order_release);
                    lshut.store(shut_id, std::memory_order_release);
                    lready.signal();
                },
                [&](std::function<void(bool)> fn) { post_hotkey = std::move(fn); },
                [&](RecorderOp cmd, SampleWindow::Mode mode, size_t arg, Recorder::AudioSlice *sl,
                    std::vector<float> *smp, size_t *cnt, Recorder::CaptureState *st) {
                    return lrec.on_op(cmd, mode, arg, sl, smp, cnt, st);
                },
                [&](size_t until, Clock::time_point dl, const std::function<bool()> &intr) {
                    return lrec.on_wait_for(until, dl, intr);
                },
                [&] { return ax_ok.load(std::memory_order_acquire); },
                [&] { prompt_count.fetch_add(1, std::memory_order_acq_rel); },
                [&](std::string_view utf8) { rendered_doc.append(utf8.data(), utf8.size()); },
                [&](size_t clusters) {
                    last_erase_clusters.store(clusters, std::memory_order_release);
                    // Simulate macOS Backspace deleting extended grapheme clusters on rendered_doc.
                    while (clusters > 0 && !rendered_doc.empty()) {
                        const size_t before = count_composed_characters(rendered_doc);
                        while (!rendered_doc.empty()) {
                            while (!rendered_doc.empty() &&
                                   (static_cast<unsigned char>(rendered_doc.back()) & 0xC0u) == 0x80u) {
                                rendered_doc.pop_back();
                            }
                            if (!rendered_doc.empty())
                                rendered_doc.pop_back();
                            if (count_composed_characters(rendered_doc) < before)
                                break;
                        }
                        --clusters;
                    }
                },
                [&](std::function<void()> fn) { post_sleep = std::move(fn); });
        });
        check(lready.wait_until(Clock::now() + std::chrono::seconds(2)), "live test daemon ready");

        // Trigger live_start while untrusted: must prompt & record ax_untrusted BEFORE any audio arrives, and grant
        // 5.0 s startup stall grace.
        post_hotkey(false);
        check(lrec.first_wait_entered.wait_until(Clock::now() + std::chrono::seconds(2)),
              "live session entered initial wait_for");
        check(prompt_count.load(std::memory_order_acquire) == 1,
              "live_start checks Accessibility upfront and prompts once before user speaks");
        check(lrec.first_wait_budget_ms.load(std::memory_order_acquire) >= 4500,
              "live_start uses 5.0 s startup stall budget while total_samples == 0");
        const auto st_untrusted = request(live_sock, "STATUS");
        check(st_untrusted && *st_untrusted == "OK recording (waiting for Accessibility)",
              "STATUS reports waiting for Accessibility during untrusted live session");
        const auto tr_start = request(live_sock, "TRACE");
        check(tr_start && tr_start->find("\"ax_untrusted\"") != std::string::npos,
              "TRACE records upfront ax_untrusted milestone on live_start");

        // Feed two 1.0 s speech ticks while STILL untrusted so LiveStream commits "Wrong 🇵🇾." in a single span into
        // untyped_commits_ (both words end <= 4800 samples, well behind the 16000/32000 right horizon).
        lrec.push_tone(16000);
        const auto tick1_dl = Clock::now() + std::chrono::seconds(2);
        while (lmodel.pass_count.load(std::memory_order_acquire) < 1 && Clock::now() < tick1_dl)
            std::this_thread::sleep_for(std::chrono::milliseconds(5));
        lrec.push_tone(16000);
        const auto tick2_dl = Clock::now() + std::chrono::seconds(2);
        while (lmodel.pass_count.load(std::memory_order_acquire) < 2 && Clock::now() < tick2_dl)
            std::this_thread::sleep_for(std::chrono::milliseconds(5));
        // Wait until actor parks in wait_for after tick 2 (wait_calls >= 3), verifying steady-state 3.0 s budget.
        const auto wait3_dl = Clock::now() + std::chrono::seconds(2);
        while (lrec.wait_calls.load(std::memory_order_acquire) < 3 && Clock::now() < wait3_dl)
            std::this_thread::sleep_for(std::chrono::milliseconds(5));
        const int64_t steady_ms = lrec.steady_wait_budget_ms.load(std::memory_order_acquire);
        check(steady_ms >= 2500 && steady_ms <= 3500, "steady-state live ticks use 3.0 s audio_stall budget");
        check(prompt_count.load(std::memory_order_acquire) == 1, "untrusted session never spams repeated TCC prompts");

        // Simulate a CoreAudio route recovery before the next tick and confirm 5.0 s post-recovery grace is restored.
        lrec.recoveries.store(1, std::memory_order_release);
        lrec.push_tone(3200);
        const auto wait4_dl = Clock::now() + std::chrono::seconds(2);
        while (lrec.post_recovery_budget_ms.load(std::memory_order_acquire) == 0 && Clock::now() < wait4_dl)
            std::this_thread::sleep_for(std::chrono::milliseconds(5));
        check(lrec.post_recovery_budget_ms.load(std::memory_order_acquire) >= 4500,
              "CoreAudio route recovery restores 5.0 s wait_for grace window");

        // Grant Accessibility mid-session, then toggle hotkey to finalize: buffered "Wrong 🇵🇾" flushes first, and
        // ". Scratch that. Right text." cancels the uncommitted open_tail '.' and erases exact 7 composed graphemes
        // ("Wrong 🇵🇾" = 7 clusters, 8 UTF-8 scalar codepoints!) leaving "Right text." with zero lost words!
        ax_ok.store(true, std::memory_order_release);
        lmodel.finalize_phase.store(true, std::memory_order_release);
        post_hotkey(false);
        const auto idle_dl = Clock::now() + std::chrono::seconds(2);
        std::optional<std::string> st_after;
        while (Clock::now() < idle_dl) {
            st_after = request(live_sock, "STATUS");
            if (st_after && *st_after == "OK idle")
                break;
            std::this_thread::sleep_for(std::chrono::milliseconds(5));
        }
        check(st_after && *st_after == "OK idle",
              "live session finalized to OK idle (clearing waiting for Accessibility)");
        check(rendered_doc == "Right text.",
              "buffered pre-grant text flushed on mid-session TCC grant and erased exact 1-Backspace flag grapheme");
        // "Wrong 🇵🇾." -> W(1) r(1) o(1) n(1) g(1) ' '(1) 🇵🇾(1!) '.'(1) = 8 composed clusters (vs 9 UTF-8 codepoints).
        check(last_erase_clusters.load(std::memory_order_acquire) == 8,
              "Scratch that emitted 8 Backspaces (composed clusters) for 'Wrong 🇵🇾.' instead of 9 scalar codepoints");

        // 7b. System sleep notification cancels an active live session immediately (privacy on lid close)
        //     and aborts an active socket_recording session with 5.0 s startup / route-recovery grace parity.
        lrec.wait_calls.store(0, std::memory_order_release);
        lrec.first_wait_budget_ms.store(0, std::memory_order_release);
        lrec.steady_wait_budget_ms.store(0, std::memory_order_release);
        lrec.post_recovery_budget_ms.store(0, std::memory_order_release);
        lrec.recoveries.store(0, std::memory_order_release);

        post_hotkey(false);
        const auto live2_dl = Clock::now() + std::chrono::seconds(2);
        while (lrec.wait_calls.load(std::memory_order_acquire) < 1 && Clock::now() < live2_dl)
            std::this_thread::sleep_for(std::chrono::milliseconds(5));
        post_sleep();
        std::optional<std::string> st_sleep_live;
        const auto sleep1_dl = Clock::now() + std::chrono::seconds(2);
        while (Clock::now() < sleep1_dl) {
            st_sleep_live = request(live_sock, "STATUS");
            if (st_sleep_live && *st_sleep_live == "OK idle")
                break;
            std::this_thread::sleep_for(std::chrono::milliseconds(5));
        }
        check(st_sleep_live && *st_sleep_live == "OK idle" &&
                  lrec.state.load(std::memory_order_acquire) == Recorder::CaptureState::stopped,
              "system sleep cancels active live dictation and stops microphone");

        lrec.wait_calls.store(0, std::memory_order_release);
        lrec.first_wait_budget_ms.store(0, std::memory_order_release);
        lrec.steady_wait_budget_ms.store(0, std::memory_order_release);
        lrec.post_recovery_budget_ms.store(0, std::memory_order_release);
        check(*request(live_sock, "START") == "OK", "socket START succeeds after sleep cancel");
        const auto sock_w1 = Clock::now() + std::chrono::seconds(2);
        while (lrec.wait_calls.load(std::memory_order_acquire) < 1 && Clock::now() < sock_w1)
            std::this_thread::sleep_for(std::chrono::milliseconds(5));
        check(lrec.first_wait_budget_ms.load(std::memory_order_acquire) >= 4500,
              "socket_recording uses 5.0 s startup stall grace while drained == 0");

        lrec.push_tone(16000);
        const auto sock_w2 = Clock::now() + std::chrono::seconds(2);
        while (lrec.wait_calls.load(std::memory_order_acquire) < 2 && Clock::now() < sock_w2)
            std::this_thread::sleep_for(std::chrono::milliseconds(5));
        const int64_t sock_steady = lrec.steady_wait_budget_ms.load(std::memory_order_acquire);
        check(sock_steady >= 2500 && sock_steady <= 3500,
              "socket_recording switches to 3.0 s audio_stall budget once audio flows");

        lrec.recoveries.store(1, std::memory_order_release);
        lrec.push_tone(16000);
        const auto sock_w3 = Clock::now() + std::chrono::seconds(2);
        while (lrec.post_recovery_budget_ms.load(std::memory_order_acquire) == 0 && Clock::now() < sock_w3)
            std::this_thread::sleep_for(std::chrono::milliseconds(5));
        check(lrec.post_recovery_budget_ms.load(std::memory_order_acquire) >= 4500,
              "socket_recording restores 5.0 s grace window and logs route_change on CoreAudio recovery");

        post_sleep();
        std::optional<std::string> st_sleep_sock;
        const auto sleep2_dl = Clock::now() + std::chrono::seconds(2);
        while (Clock::now() < sleep2_dl) {
            st_sleep_sock = request(live_sock, "STATUS");
            if (st_sleep_sock && *st_sleep_sock == "OK idle")
                break;
            std::this_thread::sleep_for(std::chrono::milliseconds(5));
        }
        check(st_sleep_sock && *st_sleep_sock == "OK idle" &&
                  lrec.state.load(std::memory_order_acquire) == Recorder::CaptureState::stopped,
              "system sleep aborts active socket_recording and stops microphone");
        const auto tr_sleep = request(live_sock, "TRACE");
        check(tr_sleep && tr_sleep->find("\"system_sleep\"") != std::string::npos &&
                  tr_sleep->find("\"route_change\"") != std::string::npos,
              "TRACE records system_sleep and socket route_change milestones");

        struct kevent trig {};
        EV_SET(&trig, lshut.load(std::memory_order_acquire), EVFILT_USER, 0, NOTE_TRIGGER, 0, nullptr);
        check(kevent(lkq.load(std::memory_order_acquire), &trig, 1, nullptr, 0, nullptr) == 0,
              "trigger live test EVFILT_USER shutdown");
        lserver.join();
        unlink((live_sock + ".lock").c_str());
    }

    // 8. Lock-free HotkeyMailbox priority coalescing: none < toggle < cancel < system_sleep < quit.
    {
        HotkeyMailbox mb;
        check(!mb.requested() && !mb.cancelled() && !mb.quitting(), "fresh HotkeyMailbox is idle");
        mb.post(HotkeyRequest::toggle);
        check(mb.requested() && !mb.cancelled(), "toggle marks requested without cancelled");
        mb.post(HotkeyRequest::cancel);
        mb.post(HotkeyRequest::toggle); // lower priority must not clobber cancel
        check(mb.cancelled() && mb.take_pending() == HotkeyRequest::cancel && !mb.requested(),
              "cancel coalesces above toggle and clears on take_pending");
        mb.post(HotkeyRequest::cancel);
        mb.post(HotkeyRequest::system_sleep);
        mb.post(HotkeyRequest::cancel);
        check(mb.cancelled() && mb.take_pending() == HotkeyRequest::system_sleep,
              "system_sleep coalesces above cancel");
        mb.post(HotkeyRequest::quit);
        mb.post(HotkeyRequest::system_sleep);
        check(mb.quitting() && mb.take_pending() == HotkeyRequest::quit && mb.quitting(),
              "quit latches permanently above all lower-priority requests");
    }

    unlink(wav_path.c_str());
    unlink((sock_path + ".lock").c_str());
    rmdir(dir.c_str());

    if (failures)
        return EXIT_FAILURE;
    std::puts("daemon-reactor-test: all passed");
    return EXIT_SUCCESS;
}
