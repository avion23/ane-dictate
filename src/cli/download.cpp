#include "cli/download.hpp"

#include <algorithm>
#include <cerrno>
#include <charconv>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <spawn.h>
#include <stdexcept>
#include <string>
#include <string_view>
#include <sys/wait.h>
#include <vector>

extern char **environ;

namespace dictate {
namespace {
namespace fs = std::filesystem;

// `resume` continues a partial `dest` (curl -C -); without it the transfer starts over.
void run_curl(const std::string &url, const fs::path &dest, bool resume) {
    std::string dest_str = dest.string();
    std::string url_str = url;
    std::vector<char *> argv{const_cast<char *>("/usr/bin/curl"), const_cast<char *>("-fL")};
    if (resume) {
        argv.push_back(const_cast<char *>("-C"));
        argv.push_back(const_cast<char *>("-"));
    }
    for (const char *arg : {"--progress-bar", "-o"})
        argv.push_back(const_cast<char *>(arg));
    argv.push_back(dest_str.data());
    argv.push_back(url_str.data());
    argv.push_back(nullptr);
    pid_t pid = 0;
    const int rc = posix_spawn(&pid, "/usr/bin/curl", nullptr, nullptr, argv.data(), environ);
    if (rc != 0)
        throw std::runtime_error(std::string("posix_spawn(/usr/bin/curl): ") + std::strerror(rc));
    int status = 0;
    pid_t waited;
    while ((waited = waitpid(pid, &status, 0)) < 0 && errno == EINTR) {}
    if (waited != pid || !WIFEXITED(status) || WEXITSTATUS(status) != 0)
        throw std::runtime_error("download failed for " + url);
}
} // namespace

bool safetensors_complete(const std::string &path) {
    std::error_code ec;
    const auto size = fs::file_size(path, ec);
    std::ifstream file(path, std::ios::binary);
    if (ec || !file || size < 8)
        return false;
    unsigned char raw[8];
    if (!file.read(reinterpret_cast<char *>(raw), 8))
        return false;
    uint64_t header_len = 0;
    for (int i = 7; i >= 0; --i)
        header_len = header_len << 8 | raw[i];
    // The format caps the header at 100 MB; this one is 240 KB.
    if (header_len < 2 || header_len > (100u << 20) || header_len > size - 8)
        return false;
    std::string header(size_t(header_len), '\0');
    if (!file.read(header.data(), std::streamsize(header.size())) || header.front() != '{')
        return false;
    // The data ends where the last tensor does: the largest end of all "data_offsets": [begin, end] pairs, however
    // the writer spaced them.
    constexpr std::string_view key = "\"data_offsets\"";
    const char *const stop = header.data() + header.size();
    const auto token = [stop](const char *&at, char want) {
        while (at < stop && (*at == ' ' || *at == '\t' || *at == '\n' || *at == '\r'))
            ++at;
        return at < stop && *at++ == want;
    };
    const auto number = [stop](const char *&at, uint64_t &value) {
        while (at < stop && *at == ' ')
            ++at;
        const auto parsed = std::from_chars(at, stop, value);
        const bool ok = parsed.ec == std::errc() && parsed.ptr != at;
        at = parsed.ptr;
        return ok;
    };
    uint64_t data_len = 0;
    size_t tensors = 0;
    for (size_t found = header.find(key); found != std::string::npos; found = header.find(key, found + 1)) {
        const char *at = header.data() + found + key.size();
        uint64_t begin = 0, end = 0;
        if (!token(at, ':') || !token(at, '[') || !number(at, begin) || !token(at, ',') || !number(at, end) ||
            !token(at, ']') || end < begin)
            return false;
        data_len = std::max(data_len, end);
        ++tensors;
    }
    return tensors > 0 && data_len == size - 8 - header_len;
}

bool vocab_complete(const std::string &path) {
    std::ifstream file(path, std::ios::binary);
    if (!file)
        return false;
    const std::string text((std::istreambuf_iterator<char>(file)), std::istreambuf_iterator<char>());
    return text.find('\n') != std::string::npos && text.find('\0') == std::string::npos;
}

void download_parakeet(const std::string &dir_str, bool stock) {
    struct Asset {
        const char *name;
        bool (*complete)(const std::string &path);
        bool resumable; // large enough to be worth continuing; a complete() file tells when it is whole
    };
    const std::string base = stock ? "https://huggingface.co/mlx-community/parakeet-tdt-0.6b-v3/resolve/main/"
                                   : "https://huggingface.co/avion23/parakeet-tdt-0.6b-v3-ane/resolve/main/";
    const Asset assets[] = {
        {"model.safetensors", safetensors_complete, true},
        {"tokenizer.vocab", vocab_complete, false},
    };
    const fs::path dir(dir_str);
    fs::create_directories(dir);
    for (const auto &asset : assets) {
        const fs::path dest = dir / asset.name;
        if (asset.complete(dest.string())) {
            std::printf("ok  %s (already there)\n", dest.c_str());
            continue;
        }
        const fs::path part = dir / (std::string(asset.name) + ".part");
        // A whole .part (an earlier run died before the rename) needs no transfer: resuming it makes the server
        // answer 416, which curl reports as a failure on every retry.
        if (!asset.complete(part.string())) {
            std::printf("downloading %s -> %s\n", asset.name, dest.c_str());
            run_curl(base + asset.name, part, asset.resumable);
            if (!asset.complete(part.string())) {
                // curl finished, so the file is all the server sent and still not a model; resuming cannot repair it.
                fs::remove(part);
                throw std::runtime_error(std::string(asset.name) + ": the download is not a complete file; removed " +
                                         part.string() + ", retry the download");
            }
        }
        fs::rename(part, dest);
        std::printf("ok  %s\n", dest.c_str());
    }
}
} // namespace dictate
