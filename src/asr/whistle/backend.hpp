#pragma once
#include "asr/transcriber.hpp"

#include <memory>
#include <string>

namespace dictate {
// Frontend -> ANE encoder -> CPU decoder from DIR as written by scripts/export.py, compiled and loaded once.
std::unique_ptr<Transcriber> make_whistle_transcriber(const std::string &model_dir);
} // namespace dictate
