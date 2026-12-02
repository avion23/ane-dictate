#include "cli/download.hpp"

#include <CommonCrypto/CommonDigest.h>
#include <cerrno>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <spawn.h>
#include <stdexcept>
#include <string>
#include <sys/wait.h>
#include <vector>

extern char **environ;

namespace dictate {
namespace {
namespace fs = std::filesystem;

std::string sha256_file(const fs::path &path) {
    std::ifstream file(path, std::ios::binary);
    if (!file)
        throw std::runtime_error(path.string() + ": cannot open");
    CC_SHA256_CTX ctx{};
    CC_SHA256_Init(&ctx);
    std::vector<char> buf(1 << 20);
    while (file.read(buf.data(), std::streamsize(buf.size())) || file.gcount() > 0)
        CC_SHA256_Update(&ctx, buf.data(), CC_LONG(file.gcount()));
    unsigned char digest[CC_SHA256_DIGEST_LENGTH];
    CC_SHA256_Final(digest, &ctx);
    char hex[CC_SHA256_DIGEST_LENGTH * 2 + 1];
    for (int i = 0; i < CC_SHA256_DIGEST_LENGTH; ++i)
        std::snprintf(hex + 2 * i, 3, "%02x", digest[i]);
    return hex;
}

void run_curl(const std::string &url, const fs::path &dest) {
    std::string dest_str = dest.string();
    char *argv[] = {
        const_cast<char *>("/usr/bin/curl"), const_cast<char *>("-fL"),     const_cast<char *>("-C"),
        const_cast<char *>("-"),             const_cast<char *>("--progress-bar"),
        const_cast<char *>("-o"),            dest_str.data(),               const_cast<char *>(url.c_str()),
        nullptr,
    };
    pid_t pid = 0;
    const int rc = posix_spawn(&pid, "/usr/bin/curl", nullptr, nullptr, argv, environ);
    if (rc != 0)
        throw std::runtime_error(std::string("posix_spawn(/usr/bin/curl): ") + std::strerror(rc));
    int status = 0;
    while (waitpid(pid, &status, 0) < 0 && errno == EINTR) {}
    if (!WIFEXITED(status) || WEXITSTATUS(status) != 0)
        throw std::runtime_error("download failed for " + url);
}
} // namespace

void download_parakeet(const std::string &dir_str) {
    struct Asset {
        const char *name, *url, *sha256;
    };
    constexpr Asset assets[] = {
        {"model.safetensors",
         "https://huggingface.co/mlx-community/parakeet-tdt-0.6b-v3/resolve/main/model.safetensors",
         "05e01c7f396c298cf7d23f61da7b504adeab698f0aaeafd9c82d198625464592"},
        {"tokenizer.vocab",
         "https://huggingface.co/mlx-community/parakeet-tdt-0.6b-v3/resolve/main/tokenizer.vocab",
         "41130ff456706304a1adec782ccc9e003c4d417e8e324353d281be958cac4e17"},
    };
    const fs::path dir(dir_str);
    fs::create_directories(dir);
    for (const auto &asset : assets) {
        const fs::path dest = dir / asset.name;
        if (fs::exists(dest) && sha256_file(dest) == asset.sha256) {
            std::printf("ok  %s (already verified)\n", dest.c_str());
            continue;
        }
        const fs::path part = dir / (std::string(asset.name) + ".part");
        std::printf("downloading %s -> %s\n", asset.name, dest.c_str());
        run_curl(asset.url, part);
        const auto got = sha256_file(part);
        if (got != asset.sha256)
            throw std::runtime_error(std::string(asset.name) + ": SHA-256 mismatch (got " + got + ", expected " +
                                     asset.sha256 + "); remove " + part.string() + " and retry");
        fs::rename(part, dest);
        std::printf("ok  %s (SHA-256 verified)\n", dest.c_str());
    }
}
} // namespace dictate
