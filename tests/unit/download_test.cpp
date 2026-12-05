// Checks what `ane-dictate download` takes for a whole file; no network.
#include "cli/download.hpp"

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <string>
#include <unistd.h>

using namespace dictate;

namespace {
int failures = 0;

void check(bool cond, const char *what) {
    if (cond)
        return;
    std::fprintf(stderr, "FAIL %s\n", what);
    ++failures;
}

void write_file(const std::filesystem::path &path, const std::string &bytes) {
    std::ofstream(path, std::ios::binary).write(bytes.data(), std::streamsize(bytes.size()));
}

// A safetensors file with `header` and `data_bytes` of tensor data.
std::string safetensors(const std::string &header, size_t data_bytes) {
    std::string out(8, '\0');
    for (int i = 0; i < 8; ++i)
        out[size_t(i)] = char(uint64_t(header.size()) >> (8 * i) & 0xff);
    return out + header + std::string(data_bytes, '\x2a');
}
} // namespace

int main() {
    const auto dir = std::filesystem::temp_directory_path() / ("ane-dictate-download-test-" + std::to_string(getpid()));
    std::filesystem::create_directories(dir);
    const auto path = (dir / "model.safetensors").string();
    const std::string header = R"({"__metadata__":{"format":"pt"},"a":{"dtype":"F32","shape":[2],"data_offsets":[0,8]},)"
                               R"("b":{"dtype":"F16","shape":[3,2],"data_offsets":[8,20]}})";

    write_file(path, safetensors(header, 20));
    check(safetensors_complete(path), "a file with all of its tensor data is complete");
    write_file(path, safetensors(R"({"a": {"dtype": "F32", "shape": [2], "data_offsets": [0, 8]}}   )", 8));
    check(safetensors_complete(path), "a header spaced as Python writes it is read too");
    write_file(path, safetensors(header, 19));
    check(!safetensors_complete(path), "a file one byte short is not");
    write_file(path, safetensors(header, 12));
    check(!safetensors_complete(path), "a transfer cut inside the data is not");
    write_file(path, safetensors(header, 21));
    check(!safetensors_complete(path), "bytes behind the last tensor are not a model");
    write_file(path, safetensors(header, 20).substr(0, 40));
    check(!safetensors_complete(path), "a transfer cut inside the header is not");
    write_file(path, "");
    check(!safetensors_complete(path), "an empty file is not");
    write_file(path, "<!DOCTYPE html><html><body>503 Service Unavailable</body></html>\n");
    check(!safetensors_complete(path), "an error page is not");
    write_file(path, safetensors(R"({"__metadata__":{}})", 0));
    check(!safetensors_complete(path), "a header without tensors is not");
    write_file(path, safetensors(R"({"a":{"dtype":"F32","shape":[2],"data_offsets":[0,x]}})", 8));
    check(!safetensors_complete(path), "a malformed offset is not");
    check(!safetensors_complete((dir / "missing").string()), "a missing file is not");
    check(!safetensors_complete(dir.string()), "a directory is not");

    const auto vocab = (dir / "tokenizer.vocab").string();
    write_file(vocab, "<unk>\t0\n\xe2\x96\x81the\t-3.2\n");
    check(vocab_complete(vocab), "a vocabulary of pieces is complete");
    write_file(vocab, "");
    check(!vocab_complete(vocab), "an empty vocabulary is not");
    write_file(vocab, std::string("\x00\x01\n\x00", 4));
    check(!vocab_complete(vocab), "binary data is no vocabulary");
    check(!vocab_complete((dir / "missing").string()), "a missing vocabulary is not");

    std::filesystem::remove_all(dir);
    if (failures)
        return EXIT_FAILURE;
    std::puts("download-test: all passed");
    return EXIT_SUCCESS;
}
