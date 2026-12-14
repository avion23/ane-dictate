#include "asr/transcriber.hpp"
#include "core/audio_io.hpp"
#include "core/stream.hpp"
#include "core/types.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <optional>
#include <pthread/qos.h>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace {
using namespace dictate;

std::string json_escape(std::string_view s) {
    std::string out = "\"";
    for (const char c : s) {
        switch (c) {
        case '"':
            out += "\\\"";
            break;
        case '\\':
            out += "\\\\";
            break;
        case '\n':
            out += "\\n";
            break;
        case '\r':
            out += "\\r";
            break;
        case '\t':
            out += "\\t";
            break;
        default:
            if (static_cast<unsigned char>(c) < 0x20) {
                char buf[8];
                std::snprintf(buf, sizeof(buf), "\\u%04x", static_cast<unsigned char>(c));
                out += buf;
            } else {
                out += c;
            }
            break;
        }
    }
    out += '"';
    return out;
}

enum class Mode : uint8_t { batch, live };

const char *mode_name(Mode mode) {
    switch (mode) {
    case Mode::batch:
        return "batch";
    case Mode::live:
        return "live";
    }
    throw std::invalid_argument("unknown mode");
}

// "batch", "live", "both" (= batch,live) or a comma-separated list of distinct modes, run in the order given.
std::vector<Mode> parse_modes(std::string_view arg) {
    if (arg == "both")
        return {Mode::batch, Mode::live};
    std::vector<Mode> modes;
    for (size_t at = 0; at <= arg.size();) {
        const size_t end = std::min(arg.find(',', at), arg.size());
        const auto name = arg.substr(at, end - at);
        if (name != "batch" && name != "live")
            throw std::invalid_argument("mode must be batch, live, both, or a comma-separated list of batch and live");
        const Mode mode = name == "batch" ? Mode::batch : Mode::live;
        if (std::find(modes.begin(), modes.end(), mode) != modes.end())
            throw std::invalid_argument("mode listed twice: " + std::string(name));
        modes.push_back(mode);
        at = end + 1;
    }
    return modes;
}

// One word of the output text. The softmax confidence is absent for a backend without word timestamps (its words
// carry a placeholder 1.0), and so are the start and end of the word in the clip; the commit lag is how much audio
// had been recorded past the end of the word when it was typed, and is absent in batch mode as well.
struct TypedWord {
    std::optional<float> confidence;
    std::optional<double> lag_ms;
    std::optional<double> commit_ms; // how much of the clip had been recorded when the word was typed; live only
    std::optional<double> start_ms, end_ms;
};

// A word of a transcript whose timestamps count from sample `origin` of the clip.
TypedWord typed_word(const Word &w, size_t origin, std::optional<double> lag_ms, std::optional<double> commit_ms) {
    if (w.end_sample == 0) // no timestamp: the confidence is a placeholder too
        return {std::nullopt, std::nullopt, commit_ms, std::nullopt, std::nullopt};
    return {w.confidence, lag_ms, commit_ms, 1000.0 * double(origin + w.start_sample) / double(sample_rate),
            1000.0 * double(origin + w.end_sample) / double(sample_rate)};
}

struct EvalResult {
    std::string text;
    std::vector<TypedWord> words; // parallel to the whitespace-separated words of `text`
    size_t eval_count = 0;
    size_t tick_count = 0;
    double frontend_ms = 0.0;
    double encoder_ms = 0.0;
    double decoder_ms = 0.0;
    double total_ms = 0.0;
    double wall_ms = 0.0;
    size_t valid_frames = 0;  // encoder frames that held audio
    size_t bucket_frames = 0; // frames of the shape buckets they ran in
};

void add_timing(EvalResult &r, const Transcriber::Timing &tm) {
    r.eval_count += tm.chunks;
    r.frontend_ms += tm.frontend_ms;
    r.encoder_ms += tm.encoder_ms;
    r.decoder_ms += tm.decoder_ms;
    r.valid_frames += tm.valid_frames;
    r.bucket_frames += tm.bucket_frames;
    r.total_ms += tm.elapsed_ms > 0.0 ? tm.elapsed_ms : (tm.frontend_ms + tm.encoder_ms + tm.decoder_ms);
}

// The transcript as LiveStream and the scorer see it: both split it at whitespace again.
std::string join_text(const std::vector<Word> &words) {
    std::string text;
    for (const auto &w : words) {
        if (!text.empty())
            text += ' ';
        text += w.text;
    }
    return text;
}

// A transcript whose word end samples count from sample `origin` of the clip.
struct Hypothesis {
    const std::vector<Word> *words;
    size_t origin;
};

// Where the `typed` words sit in `hyp`: right before its `held` trailing words (where LiveStream types from), else
// their last exact occurrence. nullopt when `hyp` is not the transcript they were typed from.
std::optional<size_t> locate_typed(const std::vector<std::string> &typed, const std::vector<Word> &hyp, size_t held) {
    const size_t n = typed.size();
    if (n == 0 || n > hyp.size())
        return std::nullopt;
    const auto at = [&](size_t from) {
        for (size_t k = 0; k < n; ++k) // up to the punctuation a word typed at a word pause is typed without
            if (!same_word(hyp[from + k].text, typed[k]))
                return false;
        return true;
    };
    if (held + n <= hyp.size() && at(hyp.size() - held - n))
        return hyp.size() - held - n;
    for (size_t from = hyp.size() - n + 1; from-- > 0;)
        if (at(from))
            return from;
    return std::nullopt;
}

// Records the words of `typed`, committed when `commit_at` samples of the clip had been recorded, with the
// confidence and end time they have in the first of `sources` that holds them.
void trace_typed(EvalResult &r, const std::string &typed, std::initializer_list<Hypothesis> sources, size_t held,
                 size_t commit_at) {
    // Text that does not start with a space completes the word typed before it (the punctuation held back at a word
    // pause): it is no word of its own.
    const bool completes = !r.text.empty() && !typed.empty() && typed.front() != ' ';
    r.text += typed;
    auto words = split_words(typed);
    if (completes && !words.empty())
        words.erase(words.begin());
    if (words.empty())
        return;
    const double commit_ms = 1000.0 * double(commit_at) / double(sample_rate);
    for (const auto &src : sources) {
        const auto from = locate_typed(words, *src.words, held);
        if (!from)
            continue;
        for (size_t k = 0; k < words.size(); ++k) {
            const Word &w = (*src.words)[*from + k];
            const size_t end = std::min(src.origin + w.end_sample, commit_at);
            r.words.push_back(
                typed_word(w, src.origin, 1000.0 * double(commit_at - end) / double(sample_rate), commit_ms));
        }
        return;
    }
    r.words.resize(r.words.size() + words.size(), {std::nullopt, std::nullopt, commit_ms, std::nullopt, std::nullopt});
}

EvalResult run_batch(Transcriber &t, const std::vector<float> &samples, Language lang) {
    EvalResult r{};
    if (!is_silent(samples)) {
        const auto words = t.words(samples, lang);
        add_timing(r, t.timing());
        r.text = join_text(words);
        for (const auto &w : words)
            r.words.push_back(typed_word(w, 0, std::nullopt, std::nullopt));
    }
    return r;
}

// The session the daemon runs, tick by tick: LiveStream::step() on every live_tick_ms of the clip, then finish_with().
EvalResult run_live(Transcriber &t, const std::vector<float> &samples, Language lang) {
    constexpr size_t tick_samples = audio::live_tick_samples;

    EvalResult r{};
    LiveStream stream;
    const LiveStream::TranscribeSpan transcribe = [&](const float *audio, size_t n, LiveStream::Pass) {
        auto words = t.words(audio, n, lang);
        add_timing(r, t.timing());
        return words;
    };
    // The transcript LiveStream settles held words from, kept in step with it; `cache_origin` is its window start.
    std::vector<Word> cache;
    size_t cache_origin = 0;

    for (size_t pos = tick_samples; pos <= samples.size(); pos = LiveStream::next_tick_sample(pos, pos)) {
        ++r.tick_count;
        const size_t off = std::min(stream.offset(), pos);
        const auto step = stream.step(samples.data() + off, pos - off, transcribe);
        const size_t held = stream.agreement().pending.size();
        trace_typed(r, step.settled, {{&cache, cache_origin}}, held, pos);
        switch (step.action) {
        case LiveStream::Action::run_words:
            trace_typed(r, step.typed, {{&step.words, step.origin}}, held, pos);
            cache = stream.last_hypothesis();
            cache_origin = stream.offset();
            break;
        case LiveStream::Action::run_long_cut:
            trace_typed(r, step.typed, {{&step.words, step.origin}}, 0, pos);
            cache.clear();
            break;
        case LiveStream::Action::skip:
            if (stream.last_hypothesis().empty())
                cache.clear(); // a long pause started a new window
            break;
        }
    }

    const size_t off = std::min(stream.offset(), samples.size());
    const auto last = stream.finish_with(samples.data() + off, samples.size() - off, transcribe);
    // finish() settles from the cached transcript instead when the final one does not continue the typed words.
    trace_typed(r, last.typed, {{&last.words, last.origin}, {&cache, cache_origin}}, 0, samples.size());
    return r;
}

EvalResult run(Mode mode, Transcriber &t, const std::vector<float> &samples, Language lang) {
    using Clock = std::chrono::steady_clock;
    const auto start = Clock::now();
    EvalResult r;
    switch (mode) {
    case Mode::batch:
        r = run_batch(t, samples, lang);
        break;
    case Mode::live:
        r = run_live(t, samples, lang);
        break;
    }
    r.wall_ms = std::chrono::duration<double, std::milli>(Clock::now() - start).count();
    return r;
}

std::string json_number(std::optional<double> value, const char *format) {
    if (!value)
        return "null";
    char buf[32];
    std::snprintf(buf, sizeof(buf), format, *value);
    return buf;
}

struct LagStats {
    std::optional<double> mean_ms, p90_ms; // absent when no word has a commit lag
};

// Mean and nearest-rank 90th percentile of the commit lags.
LagStats lag_stats(const std::vector<TypedWord> &words) {
    std::vector<double> lags;
    double sum = 0.0;
    for (const auto &w : words) {
        if (w.lag_ms) {
            lags.push_back(*w.lag_ms);
            sum += *w.lag_ms;
        }
    }
    if (lags.empty())
        return {};
    const size_t rank = (9 * lags.size() + 9) / 10 - 1; // ceil(0.9 n) - 1
    std::nth_element(lags.begin(), lags.begin() + std::ptrdiff_t(rank), lags.end());
    return {sum / double(lags.size()), lags[rank]};
}

void print_row(const std::string &wav, Mode mode, size_t n_samples, const EvalResult &r) {
    const double audio_ms = 1000.0 * double(n_samples) / double(sample_rate);
    const double duty_pct = audio_ms > 0.0 ? 100.0 * r.encoder_ms / audio_ms : 0.0;
    const LagStats lag = lag_stats(r.words);
    // The share of the encoder's frames that were padding up to the shape bucket.
    const double padding_waste_pct =
        r.bucket_frames > 0 ? 100.0 * double(r.bucket_frames - r.valid_frames) / double(r.bucket_frames) : 0.0;
    std::string confs = "[", lags = "[", commits = "[", starts = "[", ends = "[";
    for (size_t i = 0; i < r.words.size(); ++i) {
        const char *sep = i ? "," : "";
        const auto &w = r.words[i];
        confs += sep + json_number(w.confidence ? std::optional<double>(*w.confidence) : std::nullopt, "%.4f");
        lags += sep + json_number(w.lag_ms, "%.1f");
        commits += sep + json_number(w.commit_ms, "%.1f");
        starts += sep + json_number(w.start_ms, "%.1f");
        ends += sep + json_number(w.end_ms, "%.1f");
    }
    // The commit lag of the clip's last word: how long the end of an utterance waits for its last word.
    const auto last_lag = r.words.empty() ? std::nullopt : r.words.back().lag_ms;
    std::printf("{\"wav\":%s,\"mode\":\"%s\",\"audio_s\":%.3f,\"eval_count\":%zu,\"tick_count\":%zu,"
                "\"frontend_ms\":%.2f,\"encoder_ms\":%.2f,\"decoder_ms\":%.2f,\"total_ms\":%.2f,\"wall_ms\":%.2f,"
                "\"duty_pct\":%.2f,\"mean_commit_lag_ms\":%s,\"p90_commit_lag_ms\":%s,\"word_confs\":%s],"
                "\"word_lags_ms\":%s],\"last_word_lag_ms\":%s,\"word_commit_ms\":%s],\"valid_frames\":%zu,"
                "\"bucket_frames\":%zu,\"padding_waste_pct\":%.2f,\"word_starts_ms\":%s],\"word_ends_ms\":%s],"
                "\"text\":%s}\n",
                json_escape(wav).c_str(), mode_name(mode), audio_ms / 1000.0, r.eval_count, r.tick_count,
                r.frontend_ms, r.encoder_ms, r.decoder_ms, r.total_ms, r.wall_ms, duty_pct,
                json_number(lag.mean_ms, "%.1f").c_str(), json_number(lag.p90_ms, "%.1f").c_str(), confs.c_str(),
                lags.c_str(), json_number(last_lag, "%.1f").c_str(), commits.c_str(), r.valid_frames, r.bucket_frames,
                padding_waste_pct, starts.c_str(), ends.c_str(), json_escape(r.text).c_str());
}
} // namespace

int main(int argc, char **argv) {
    try {
        (void)pthread_set_qos_class_self_np(QOS_CLASS_USER_INTERACTIVE, 0);
        Backend backend = Backend::cohere_coreml;
        Precision precision = Precision::q8;
        std::string model_dir, vocab_path;
        std::vector<Mode> modes{Mode::live};
        Language lang = Language::detect;
        LanguageMask lang_mask = LanguageMask::all_supported();
        std::optional<bool> clean_mode;
        std::vector<std::string> wavs;

        for (int i = 1; i < argc; ++i) {
            const std::string arg = argv[i];
            if (arg == "--backend" && i + 1 < argc) {
                const auto b = parse_backend(argv[++i]);
                if (!b)
                    throw std::invalid_argument("unknown backend");
                backend = *b;
            } else if (arg == "--precision" && i + 1 < argc) {
                const auto p = parse_precision(argv[++i]);
                if (!p)
                    throw std::invalid_argument("unknown precision");
                precision = *p;
            } else if (arg == "--model" && i + 1 < argc) {
                model_dir = argv[++i];
            } else if (arg == "--mode" && i + 1 < argc) {
                modes = parse_modes(argv[++i]);
            } else if (arg == "--lang" && i + 1 < argc) {
                const auto m = LanguageMask::parse(argv[++i]);
                if (!m)
                    throw std::invalid_argument("unknown language");
                lang_mask = *m;
                lang = m->primary_or_detect();
            } else if (arg == "--vocab" && i + 1 < argc) {
                vocab_path = argv[++i];
            } else if (arg == "--clean") {
                clean_mode = true;
            } else if (arg == "--verbatim") {
                clean_mode = false;
            } else if (!arg.empty() && arg[0] != '-') {
                wavs.push_back(arg);
            } else {
                throw std::invalid_argument("unknown option: " + arg);
            }
        }
        if (model_dir.empty() || wavs.empty()) {
            std::fprintf(stderr, "usage: eval-stream --model DIR [--backend B] [--precision P] "
                                 "[--mode batch|live|both|batch,live] [--lang L] [--clean|--verbatim] "
                                 "[--vocab PATH] WAV...\n");
            return 2;
        }

        const auto load_start = Clock::now();
        const auto transcriber = make_transcriber(backend, model_dir, precision);
        transcriber->set_active_languages(lang_mask);
        if (clean_mode)
            transcriber->set_clean_mode(*clean_mode);
        if (!vocab_path.empty())
            transcriber->set_vocab(vocab_path);
        const double load_ms = std::chrono::duration<double, std::milli>(Clock::now() - load_start).count();

        // One row per clip and mode, clip by clip: each WAV is read once and the model is loaded once for all modes.
        std::vector<double> wall_ms(modes.size(), 0.0);
        double audio_s = 0.0;
        for (const auto &wav : wavs) {
            const auto samples = read_wav(wav);
            audio_s += double(samples.size()) / double(sample_rate);
            for (size_t m = 0; m < modes.size(); ++m) {
                const EvalResult r = run(modes[m], *transcriber, samples, lang);
                wall_ms[m] += r.wall_ms;
                print_row(wav, modes[m], samples.size(), r);
            }
        }
        for (size_t m = 0; m < modes.size(); ++m)
            std::fprintf(stderr, "eval-stream: mode=%s clips=%zu audio_s=%.3f wall_ms=%.2f rtfx=%.2f load_ms=%.2f\n",
                         mode_name(modes[m]), wavs.size(), audio_s, wall_ms[m],
                         wall_ms[m] > 0.0 ? audio_s * 1000.0 / wall_ms[m] : 0.0, load_ms);
        return 0;
    } catch (const std::exception &e) {
        std::fprintf(stderr, "eval-stream error: %s\n", e.what());
        return 1;
    }
}
