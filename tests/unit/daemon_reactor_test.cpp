// Proves the daemon kqueue ClientReactor stays strictly non-blocking while EngineActor executes slow inference:
// - STATUS, TRACE, and ABORT complete in < 10 ms while a slow TRANSCRIBE is in flight on EngineActor.
// - Bounded SocketCall pool (cap 4) fails fast with "ERR busy" on the 5th concurrent async request without
//   blocking control commands.
// - Disconnecting a pending client never crashes, leaks slots, or stalls subsequent requests.
#include "asr/transcriber.hpp"
#include "daemon/ipc.hpp"
#include "daemon/server.hpp"
#include "platform/wake_signal.hpp"

#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <string>
#include <sys/event.h>
#include <sys/socket.h>
#include <sys/un.h>
#include <thread>
#include <unistd.h>
#include <vector>

using namespace dictate;
using namespace dictate::ipc;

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
    std::chrono::milliseconds hold_timeout{400};
    WakeSignal entered;
    WakeSignal release;

    const char *encoder_device() const override { return "test"; }
    void set_vocab(const std::string &) override { vocab_reloads.fetch_add(1, std::memory_order_relaxed); }

  protected:
    std::string transcribe(const float *, size_t, Language) override {
        calls.fetch_add(1, std::memory_order_acq_rel);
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
    opts.precision = Precision::q8;
    opts.socket = sock_path;
    opts.language = Language::en;
    opts.hotkeys = false;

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
        std::this_thread::sleep_for(std::chrono::milliseconds(15));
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
            std::this_thread::sleep_for(std::chrono::milliseconds(15));
            (void)request(sock_path, "STATUS");
        } // vanishing client closes while pending
        model.release.signal();
        const auto holder_reply = read_line(holder.get(), max_reply, Clock::now() + std::chrono::seconds(2));
        check(holder_reply && *holder_reply == "OK hello from test", "holder completed despite sibling disconnect");
        const auto wait_deadline = Clock::now() + std::chrono::seconds(2);
        while (model.calls.load(std::memory_order_acquire) < before_calls + 2 && Clock::now() < wait_deadline)
            std::this_thread::sleep_for(std::chrono::milliseconds(5));
        check(model.calls.load(std::memory_order_acquire) >= before_calls + 2, "vanished job finished on actor");
        std::this_thread::sleep_for(std::chrono::milliseconds(15));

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

    unlink(wav_path.c_str());
    unlink((sock_path + ".lock").c_str());
    rmdir(dir.c_str());

    if (failures)
        return EXIT_FAILURE;
    std::puts("daemon-reactor-test: all passed");
    return EXIT_SUCCESS;
}
