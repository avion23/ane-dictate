#include "cli/batch.hpp"

#include "asr/long_audio.hpp"
#include "platform/audio_file.hpp"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <map>
#include <pthread/qos.h>
#include <stdexcept>
#include <string_view>
#include <system_error>
#include <unistd.h>

namespace dictate {
namespace {
namespace fs = std::filesystem;

// What a directory is searched for; a file named on the command line is tried whatever it is called.
constexpr std::string_view audio_extensions[] = {"wav", "wave", "aif", "aiff", "aifc", "caf", "m4a", "m4b",
                                                 "mp4", "aac",  "mp3", "flac", "amr",  "3gp", "au"};

constexpr char fold_ascii_lower(char c) noexcept {
    return (c >= 'A' && c <= 'Z') ? static_cast<char>(c + ('a' - 'A')) : c;
}

constexpr bool equals_ascii_ci(std::string_view a, std::string_view b) noexcept {
    if (a.size() != b.size())
        return false;
    for (size_t i = 0; i < a.size(); ++i) {
        if (fold_ascii_lower(a[i]) != fold_ascii_lower(b[i]))
            return false;
    }
    return true;
}

constexpr bool is_audio_extension(std::string_view ext) noexcept {
    for (const std::string_view known : audio_extensions) {
        if (equals_ascii_ci(ext, known))
            return true;
    }
    return false;
}

constexpr bool is_single_stream_format(TranscriptFormat format) noexcept {
    switch (format) {
    case TranscriptFormat::line:
    case TranscriptFormat::srt:
    case TranscriptFormat::vtt:
    case TranscriptFormat::json:
        return true;
    case TranscriptFormat::txt:
    case TranscriptFormat::md:
        return false;
    }
    return true;
}

static_assert(is_audio_extension("FLAC") && is_audio_extension("m4a") && !is_audio_extension("txt"));
static_assert(is_single_stream_format(TranscriptFormat::json) && !is_single_stream_format(TranscriptFormat::txt));

bool is_audio_name(const fs::path &path) {
    const std::string ext_str = path.extension().string();
    return ext_str.size() >= 2 && is_audio_extension(std::string_view(ext_str).substr(1));
}

bool is_hidden_name(const fs::path &path) {
    const std::string name = path.filename().string();
    return !name.empty() && name.front() == '.';
}

// The audio files of `dir`, with everything below it if `recursive`, sorted by path. Hidden entries are skipped.
std::vector<fs::path> audio_files(const fs::path &dir, bool recursive) {
    std::vector<fs::path> found;
    const auto take = [&](const fs::directory_entry &entry) {
        std::error_code ec;
        if (entry.is_regular_file(ec) && !ec && is_audio_name(entry.path()) && !is_hidden_name(entry.path()))
            found.push_back(entry.path());
    };
    const auto options = fs::directory_options::skip_permission_denied;
    if (recursive) {
        for (auto it = fs::recursive_directory_iterator(dir, options); it != fs::recursive_directory_iterator(); ++it) {
            std::error_code ec;
            if (it->is_directory(ec) && !ec && is_hidden_name(it->path()))
                it.disable_recursion_pending();
            else
                take(*it);
        }
    } else {
        for (const auto &entry : fs::directory_iterator(dir, options))
            take(entry);
    }
    std::sort(found.begin(), found.end());
    return found;
}

std::string clock_time(double seconds) {
    return format_hms((std::isfinite(seconds) && seconds > 0.0) ? size_t(seconds) : 0);
}

// The status line of the recording being transcribed, on a terminal; nothing anywhere else.
class Progress {
    bool live_;
    Clock::time_point drawn_{};

  public:
    explicit Progress(bool enabled) : live_(enabled && isatty(STDERR_FILENO)) {}

    void draw(size_t index, size_t count, const std::string &title, size_t done, size_t total, double elapsed_ms) {
        if (!live_ || (drawn_ != Clock::time_point{} && ms_since(drawn_) < 100.0))
            return;
        drawn_ = Clock::now();
        const double audio_s = double(done) / double(sample_rate);
        const double speed = elapsed_ms > 0.0 ? audio_s * 1000.0 / elapsed_ms : 0.0;
        std::string line = "\r[" + std::to_string(index + 1) + "/" + std::to_string(count) + "] " + title + "  ";
        if (total > 0) {
            constexpr size_t width = 24;
            const double share = std::min(1.0, double(done) / double(total));
            const size_t filled = size_t(share * double(width));
            line += "[" + std::string(filled, '#') + std::string(width - filled, '-') + "] ";
            char pct[16];
            std::snprintf(pct, sizeof pct, "%3.0f%%  ", 100.0 * share);
            line += pct + clock_time(audio_s) + " / " + clock_time(double(total) / double(sample_rate));
        } else {
            line += clock_time(audio_s);
        }
        char tail[32];
        std::snprintf(tail, sizeof tail, "  %.0fx\x1b[K", speed);
        std::fputs((line + tail).c_str(), stderr);
        std::fflush(stderr);
    }
    // Clears the status line so that an ordinary line can be printed.
    void clear() {
        if (live_)
            std::fputs("\r\x1b[K", stderr);
        drawn_ = {};
    }
};

std::string with_extension(fs::path path, TranscriptFormat format) {
    return path.replace_extension(transcript_extension(format)).string();
}
} // namespace

std::vector<BatchJob> plan_batch(const BatchOptions &options) {
    if (!options.output.empty() && !options.output_dir.empty())
        throw std::runtime_error("--output and --output-dir exclude each other");
    if (!options.output_dir.empty()) {
        std::error_code ec;
        const auto st = fs::status(options.output_dir, ec);
        if (!ec && fs::exists(st) && !fs::is_directory(st))
            throw std::runtime_error(options.output_dir + ": --output-dir exists and is not a directory");
    }
    if (!options.output.empty()) {
        std::error_code ec;
        const auto st = fs::status(options.output, ec);
        if (!ec && fs::is_directory(st))
            throw std::runtime_error(options.output + ": --output is a directory; use --output-dir");
    }
    std::vector<BatchJob> jobs;
    for (const auto &input : options.inputs) {
        const fs::path path(input);
        std::error_code ec;
        const auto status = fs::status(path, ec);
        if (!ec && fs::is_directory(status)) {
            const auto files = audio_files(path, options.recursive);
            for (const auto &file : files) {
                // A recording keeps its place under the directory it was found in.
                const fs::path rel = file.lexically_relative(path);
                jobs.push_back({file.string(), options.output_dir.empty() ? "" : with_extension(fs::path(options.output_dir) / rel, options.format),
                                file.filename().string()});
            }
        } else if (!ec && fs::is_regular_file(status)) {
            jobs.push_back({input, options.output_dir.empty() ? "" : with_extension(fs::path(options.output_dir) / path.filename(), options.format),
                            path.filename().string()});
        } else if (!ec && fs::exists(status)) {
            throw std::runtime_error(input + ": neither a file nor a directory");
        } else if (ec && ec != std::errc::no_such_file_or_directory && ec != std::errc::not_a_directory) {
            throw std::runtime_error(input + ": " + ec.message());
        } else {
            throw std::runtime_error(input + ": no such file or directory");
        }
    }
    if (jobs.empty())
        throw std::runtime_error(std::string("no audio files found") +
                                 (options.recursive ? "" : " (pass --recursive to search below the directories)"));
    if (!options.output.empty()) {
        if (jobs.size() != 1)
            throw std::runtime_error("--output takes one recording, got " + std::to_string(jobs.size()) +
                                     "; use --output-dir for several");
        jobs.front().output = options.output;
    }
    if (jobs.size() > 1 && jobs.front().output.empty() && is_single_stream_format(options.format))
        throw std::runtime_error(std::string("standard output takes one ") + transcript_extension(options.format) +
                                 " document, got " + std::to_string(jobs.size()) + " recordings; use --output-dir");
    // No transcript replaces a recording, and no two recordings share one transcript.
    std::map<std::string, std::string> written;
    const auto canonical = [](const std::string &p) {
        std::error_code ec;
        const fs::path wc = fs::weakly_canonical(p, ec);
        if (!ec && !wc.empty())
            return wc.string();
        std::error_code abs_ec;
        const fs::path abs = fs::absolute(p, abs_ec);
        return (!abs_ec && !abs.empty()) ? abs.lexically_normal().string() : fs::path(p).lexically_normal().string();
    };
    for (const auto &job : jobs)
        written.emplace(canonical(job.input), "");
    for (const auto &job : jobs) {
        if (job.output.empty())
            continue;
        const auto [at, fresh] = written.emplace(canonical(job.output), job.input);
        if (fresh)
            continue;
        if (at->second.empty())
            throw std::runtime_error(job.output + ": the transcript of " + job.input + " would replace a recording");
        throw std::runtime_error(job.output + ": both " + at->second + " and " + job.input +
                                 " would be written there; transcribe them into separate directories");
    }
    return jobs;
}

int run_batch(const BatchOptions &options, const std::vector<BatchJob> &jobs, Transcriber &transcriber) {
    (void)pthread_set_qos_class_self_np(QOS_CLASS_USER_INTERACTIVE, 0);
    Progress progress(!options.quiet);
    size_t failed = 0, total_samples = 0;
    const auto batch_start = Clock::now();
    for (size_t index = 0; index < jobs.size(); ++index) {
        const BatchJob &job = jobs[index];
        const std::string part = job.output.empty() ? "" : job.output + ".part";
        try {
            AudioFile audio(job.input);
            std::ofstream file;
            if (!job.output.empty()) {
                const fs::path parent = fs::path(job.output).parent_path();
                if (!parent.empty())
                    fs::create_directories(parent);
                file.open(part, std::ios::binary | std::ios::trunc);
                if (!file)
                    throw std::runtime_error("cannot write " + part);
            }
            std::ostream &out = job.output.empty() ? std::cout : file;
            // Several documents on standard output: each under the name of its recording.
            if (job.output.empty() && jobs.size() > 1 && options.format == TranscriptFormat::txt)
                out << (index ? "\n" : "") << "==> " << job.input << " <==\n";
            else if (job.output.empty() && index)
                out << '\n';
            TranscriptWriter writer(out, options.format, job.title);
            const auto start = Clock::now();
            const size_t estimate = audio.estimated_samples();
            const auto result = transcribe_long(
                transcriber, [&](float *dst, size_t max) { return audio.read(dst, max); }, options.language,
                [&](std::vector<Word> &&words, size_t end_sample) {
                    writer.add(words);
                    progress.draw(index, jobs.size(), job.title, end_sample, std::max(estimate, end_sample), ms_since(start));
                });
            writer.finish(result.samples);
            out.flush();
            if (!out)
                throw std::runtime_error("cannot write " + (job.output.empty() ? std::string("standard output") : part));
            if (!job.output.empty()) {
                file.close();
                if (!file)
                    throw std::runtime_error("cannot write " + part);
                fs::rename(part, job.output);
            }
            total_samples += result.samples;
            progress.clear();
            if (!options.quiet) {
                const double seconds = ms_since(start) / 1000.0, audio_s = double(result.samples) / double(sample_rate);
                std::fprintf(stderr, "%s: %s in %.2f s (%.0fx realtime)%s%s\n", job.input.c_str(),
                             clock_time(audio_s).c_str(), seconds, seconds > 0.0 ? audio_s / seconds : 0.0,
                             job.output.empty() ? "" : " -> ", job.output.c_str());
            }
        } catch (const std::exception &error) {
            progress.clear();
            std::error_code ec;
            if (!part.empty())
                fs::remove(part, ec);
            // AudioFile names the path itself.
            const std::string what = error.what();
            std::fprintf(stderr, "ane-dictate: %s%s\n", what.rfind(job.input, 0) == 0 ? "" : (job.input + ": ").c_str(),
                         what.c_str());
            ++failed;
        }
    }
    if (!options.quiet && jobs.size() > 1) {
        const double seconds = ms_since(batch_start) / 1000.0, audio_s = double(total_samples) / double(sample_rate);
        std::fprintf(stderr, "%zu of %zu recordings, %s of audio in %.1f s (%.0fx realtime)\n", jobs.size() - failed,
                     jobs.size(), clock_time(audio_s).c_str(), seconds, seconds > 0.0 ? audio_s / seconds : 0.0);
    }
    return failed ? 1 : 0;
}
} // namespace dictate
