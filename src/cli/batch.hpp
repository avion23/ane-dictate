#pragma once
#include "asr/transcriber.hpp"
#include "core/transcript.hpp"
#include "core/types.hpp"

#include <string>
#include <vector>

namespace dictate {
// What `ane-dictate transcribe` is asked for.
struct BatchOptions {
    std::vector<std::string> inputs; // audio files and directories of them
    bool recursive = false;          // directories with everything below them
    TranscriptFormat format = TranscriptFormat::txt;
    std::string output;     // the one transcript goes here
    std::string output_dir; // or every transcript goes here, named after its recording; neither: standard output
    bool quiet = false;     // no progress and no summary on standard error
    Language language = Language::detect;
    LanguageMask active_languages = LanguageMask::all_supported();
};

// One recording to transcribe.
struct BatchJob {
    std::string input;
    std::string output; // empty: standard output
    std::string title;  // the file name of the recording
};

// The recordings `options` names, in the order given (those of a directory sorted by path), each with where its
// transcript goes. Throws std::runtime_error for what cannot be done before any audio is read: a path that does not
// exist, no audio file at all, --output with several recordings, several subtitle or JSON documents on standard
// output, two recordings whose transcripts would have the same name, a transcript that would replace a recording.
std::vector<BatchJob> plan_batch(const BatchOptions &options);

// Transcribes every job with `transcriber`, each recording in constant memory, a transcript file appearing under its
// name only once it is whole. Progress and a line per recording go to standard error unless quiet. A recording that
// cannot be read is reported there and the others still run. Returns the process exit code: 0, or 1 if one failed.
int run_batch(const BatchOptions &options, const std::vector<BatchJob> &jobs, Transcriber &transcriber);
} // namespace dictate
