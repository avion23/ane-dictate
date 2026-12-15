#include "cli/download.hpp"
#include "ane/safetensors.hpp"

#import <CoreFoundation/CoreFoundation.h>
#import <Foundation/Foundation.h>
#import <Network/Network.h>

#include <algorithm>
#include <array>
#include <cerrno>
#include <charconv>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <stdexcept>
#include <string>
#include <string_view>
#include <unordered_set>
#include <vector>

@interface AneCliDownloadDelegate : NSObject <NSURLSessionDataDelegate>
@property(nonatomic, assign) CFRunLoopRef runLoop;
@property(nonatomic, copy) NSString *partPath;
@property(nonatomic, assign) uint64_t resumeOffset;
@property(nonatomic, assign) uint64_t bytesWritten;
@property(nonatomic, assign) int64_t totalExpected;
@property(nonatomic, assign) int64_t lastReportedPct;
@property(nonatomic, assign) NSInteger httpStatus;
@property(nonatomic, copy) NSString *failureMessage;
@property(nonatomic, assign) BOOL completed;
@end

@implementation AneCliDownloadDelegate {
    NSFileHandle *_handle;
}

- (void)closeHandle {
    if (_handle) {
        [_handle closeFile];
        _handle = nil;
    }
}

- (void)URLSession:(NSURLSession *)session
              dataTask:(NSURLSessionDataTask *)dataTask
    didReceiveResponse:(NSURLResponse *)response
     completionHandler:(void (^)(NSURLSessionResponseDisposition))completionHandler {
    (void)session;
    (void)dataTask;
    NSHTTPURLResponse *http = [response isKindOfClass:[NSHTTPURLResponse class]] ? (NSHTTPURLResponse *)response : nil;
    self.httpStatus = http ? http.statusCode : 0;
    if (self.httpStatus != 200 && self.httpStatus != 206) {
        self.failureMessage = [NSString stringWithFormat:@"HTTP %ld", (long)self.httpStatus];
        completionHandler(NSURLSessionResponseCancel);
        return;
    }

    NSFileManager *fm = [NSFileManager defaultManager];
    if (self.httpStatus == 200 || self.resumeOffset == 0) {
        // Server ignored Range or fresh start: recreate empty .part file.
        self.resumeOffset = 0;
        if (![fm createFileAtPath:self.partPath contents:nil attributes:nil]) {
            self.failureMessage = @"failed to create .part staging file";
            completionHandler(NSURLSessionResponseCancel);
            return;
        }
    }

    _handle = [NSFileHandle fileHandleForWritingAtPath:self.partPath];
    if (!_handle) {
        self.failureMessage = @"failed to open .part file for writing";
        completionHandler(NSURLSessionResponseCancel);
        return;
    }
    NSError *seekErr = nil;
    if (self.httpStatus == 206 && self.resumeOffset > 0) {
        if (![_handle seekToEndReturningOffset:NULL error:&seekErr]) {
            NSString *seekDesc = seekErr.localizedDescription;
            self.failureMessage = seekDesc ? seekDesc : @"failed seeking .part file";
            [self closeHandle];
            completionHandler(NSURLSessionResponseCancel);
            return;
        }
    }
    self.bytesWritten = self.resumeOffset;
    const int64_t respExpected = response.expectedContentLength;
    self.totalExpected = respExpected > 0 ? int64_t(self.resumeOffset) + respExpected : -1;
    self.lastReportedPct = -1;
    completionHandler(NSURLSessionResponseAllow);
}

- (void)URLSession:(NSURLSession *)session dataTask:(NSURLSessionDataTask *)dataTask didReceiveData:(NSData *)data {
    (void)session;
    if (!_handle)
        return;
    NSError *writeErr = nil;
    if (![_handle writeData:data error:&writeErr]) {
        NSString *writeDesc = writeErr.localizedDescription;
        self.failureMessage = writeDesc ? writeDesc : @"disk write failed";
        [self closeHandle];
        [dataTask cancel];
        return;
    }
    self.bytesWritten += uint64_t(data.length);
    if (self.totalExpected > 0) {
        const int64_t pct = int64_t((double(self.bytesWritten) * 100.0) / double(self.totalExpected));
        if (pct != self.lastReportedPct && (pct % 5 == 0 || pct == 100)) {
            self.lastReportedPct = pct;
            std::fprintf(stderr, "\r  %3lld%% (%llu / %lld MB)", (long long)pct,
                         (unsigned long long)(self.bytesWritten / 1000000ULL),
                         (long long)(self.totalExpected / 1000000LL));
            std::fflush(stderr);
        }
    }
}

- (void)URLSession:(NSURLSession *)session task:(NSURLSessionTask *)task didCompleteWithError:(NSError *)error {
    (void)session;
    (void)task;
    [self closeHandle];
    if (self.lastReportedPct >= 0) {
        std::fprintf(stderr, "\n");
    }
    if (error && !self.failureMessage) {
        if ([error.domain isEqualToString:NSURLErrorDomain] &&
            (error.code == NSURLErrorNetworkConnectionLost || error.code == NSURLErrorNotConnectedToInternet ||
             error.code == NSURLErrorDataNotAllowed)) {
            self.failureMessage =
                @"Paused — connect to unmetered Wi-Fi (Personal Hotspot, cellular & Low Data Mode are off by default; "
                @"pass --allow-metered to override)";
        } else {
            NSString *errDesc = error.localizedDescription;
            self.failureMessage = errDesc ? errDesc : @"transfer failed";
        }
    }
    self.completed = YES;
    if (self.runLoop) {
        CFRunLoopStop(self.runLoop);
    }
}

@end

namespace dictate {
namespace {
namespace fs = std::filesystem;

// Exact FIPS 180-4 SHA-256 (pure C++17 constexpr, zero external/deprecated SDK dependencies).
class Sha256 {
    static constexpr std::array<uint32_t, 64> kRoundConstants = {
        0x428a2f98u, 0x71374491u, 0xb5c0fbcfu, 0xe9b5dba5u, 0x3956c25bu, 0x59f111f1u, 0x923f82a4u, 0xab1c5ed5u,
        0xd807aa98u, 0x12835b01u, 0x243185beu, 0x550c7dc3u, 0x72be5d74u, 0x80deb1feu, 0x9bdc06a7u, 0xc19bf174u,
        0xe49b69c1u, 0xefbe4786u, 0x0fc19dc6u, 0x240ca1ccu, 0x2de92c6fu, 0x4a7484aau, 0x5cb0a9dcu, 0x76f988dau,
        0x983e5152u, 0xa831c66du, 0xb00327c8u, 0xbf597fc7u, 0xc6e00bf3u, 0xd5a79147u, 0x06ca6351u, 0x14292967u,
        0x27b70a85u, 0x2e1b2138u, 0x4d2c6dfcu, 0x53380d13u, 0x650a7354u, 0x766a0abbu, 0x81c2c92eu, 0x92722c85u,
        0xa2bfe8a1u, 0xa81a664bu, 0xc24b8b70u, 0xc76c51a3u, 0xd192e819u, 0xd6990624u, 0xf40e3585u, 0x106aa070u,
        0x19a4c116u, 0x1e376c08u, 0x2748774cu, 0x34b0bcb5u, 0x391c0cb3u, 0x4ed8aa4au, 0x5b9cca4fu, 0x682e6ff3u,
        0x748f82eeu, 0x78a5636fu, 0x84c87814u, 0x8cc70208u, 0x90befffau, 0xa4506cebu, 0xbef9a3f7u, 0xc67178f2u};

    std::array<uint32_t, 8> state_ = {0x6a09e667u, 0xbb67ae85u, 0x3c6ef372u, 0xa54ff53au,
                                      0x510e527fu, 0x9b05688cu, 0x1f83d9abu, 0x5be0cd19u};
    uint64_t total_bytes_ = 0;
    std::array<uint8_t, 64> buf_{};
    size_t buf_len_ = 0;

    static constexpr uint32_t rotr(uint32_t x, unsigned n) noexcept { return (x >> n) | (x << (32 - n)); }

    constexpr void compress(const uint8_t *block) noexcept {
        std::array<uint32_t, 64> w{};
        for (size_t i = 0; i < 16; ++i) {
            w[i] = (uint32_t(block[i * 4]) << 24) | (uint32_t(block[i * 4 + 1]) << 16) |
                   (uint32_t(block[i * 4 + 2]) << 8) | uint32_t(block[i * 4 + 3]);
        }
        for (size_t i = 16; i < 64; ++i) {
            const uint32_t s0 = rotr(w[i - 15], 7) ^ rotr(w[i - 15], 18) ^ (w[i - 15] >> 3);
            const uint32_t s1 = rotr(w[i - 2], 17) ^ rotr(w[i - 2], 19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16] + s0 + w[i - 7] + s1;
        }
        uint32_t a = state_[0], b = state_[1], c = state_[2], d = state_[3];
        uint32_t e = state_[4], f = state_[5], g = state_[6], h = state_[7];
        for (size_t i = 0; i < 64; ++i) {
            const uint32_t S1 = rotr(e, 6) ^ rotr(e, 11) ^ rotr(e, 25);
            const uint32_t ch = (e & f) ^ ((~e) & g);
            const uint32_t temp1 = h + S1 + ch + kRoundConstants[i] + w[i];
            const uint32_t S0 = rotr(a, 2) ^ rotr(a, 13) ^ rotr(a, 22);
            const uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
            const uint32_t temp2 = S0 + maj;
            h = g;
            g = f;
            f = e;
            e = d + temp1;
            d = c;
            c = b;
            b = a;
            a = temp1 + temp2;
        }
        state_[0] += a;
        state_[1] += b;
        state_[2] += c;
        state_[3] += d;
        state_[4] += e;
        state_[5] += f;
        state_[6] += g;
        state_[7] += h;
    }

  public:
    constexpr void update(const uint8_t *data, size_t len) noexcept {
        total_bytes_ += len;
        size_t offset = 0;
        if (buf_len_ > 0) {
            const size_t take = std::min(len, 64 - buf_len_);
            for (size_t i = 0; i < take; ++i)
                buf_[buf_len_ + i] = data[i];
            buf_len_ += take;
            offset += take;
            if (buf_len_ == 64) {
                compress(buf_.data());
                buf_len_ = 0;
            }
        }
        while (offset + 64 <= len) {
            compress(data + offset);
            offset += 64;
        }
        if (offset < len) {
            buf_len_ = len - offset;
            for (size_t i = 0; i < buf_len_; ++i)
                buf_[i] = data[offset + i];
        }
    }

    constexpr std::array<char, 64> finish_hex() noexcept {
        const uint64_t bit_len = total_bytes_ * 8ULL;
        const uint8_t one = 0x80u;
        update(&one, 1);
        const uint8_t zero = 0x00u;
        while (buf_len_ != 56)
            update(&zero, 1);
        std::array<uint8_t, 8> len_be{};
        for (size_t i = 0; i < 8; ++i)
            len_be[i] = uint8_t((bit_len >> ((7 - i) * 8)) & 0xffu);
        update(len_be.data(), len_be.size());
        constexpr char hex[] = "0123456789abcdef";
        std::array<char, 64> out{};
        for (size_t i = 0; i < 8; ++i) {
            for (size_t b = 0; b < 4; ++b) {
                const uint8_t byte = uint8_t((state_[i] >> ((3 - b) * 8)) & 0xffu);
                out[i * 8 + b * 2] = hex[byte >> 4];
                out[i * 8 + b * 2 + 1] = hex[byte & 0x0fu];
            }
        }
        return out;
    }

    std::string hex_digest() noexcept {
        const auto hex = finish_hex();
        return std::string(hex.data(), hex.size());
    }

    static constexpr std::array<char, 64> hash_ascii_hex(std::string_view text) noexcept {
        Sha256 h;
        for (const char ch : text) {
            const uint8_t b = static_cast<uint8_t>(ch);
            h.update(&b, 1);
        }
        return h.finish_hex();
    }
};

static_assert([]() constexpr {
    const auto empty_h = Sha256::hash_ascii_hex("");
    const auto abc_h = Sha256::hash_ascii_hex("abc");
    return std::string_view(empty_h.data(), empty_h.size()) ==
               "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855" &&
           std::string_view(abc_h.data(), abc_h.size()) ==
               "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad";
}());

// Single-thread run-loop preflight verifying unmetered Wi-Fi (no locks/semaphores).
void enforce_unmetered_wifi_preflight(bool allow_metered) {
    if (allow_metered)
        return;
    @autoreleasepool {
        CFRunLoopRef rl = CFRunLoopGetCurrent();
        __block bool got_path = false;
        __block bool satisfied = true;
        __block bool is_cellular = false;
        __block bool is_expensive = false;
        __block bool is_constrained = false;

        nw_path_monitor_t mon = nw_path_monitor_create();
        nw_path_monitor_set_queue(mon, dispatch_get_main_queue());
        nw_path_monitor_set_update_handler(mon, ^(nw_path_t path) {
            if (got_path)
                return;
            got_path = true;
            satisfied = (nw_path_get_status(path) == nw_path_status_satisfied);
            is_cellular = nw_path_uses_interface_type(path, nw_interface_type_cellular);
            is_expensive = nw_path_is_expensive(path);
            is_constrained = nw_path_is_constrained(path);
            CFRunLoopStop(rl);
        });
        nw_path_monitor_start(mon);
        const auto deadline = dictate::Clock::now() + std::chrono::seconds(2);
        while (!got_path) {
            const auto now = dictate::Clock::now();
            if (now >= deadline)
                break;
            const CFTimeInterval rem = std::chrono::duration<CFTimeInterval>(deadline - now).count();
            CFRunLoopRunInMode(kCFRunLoopDefaultMode, rem, true);
        }
        nw_path_monitor_cancel(mon);

        if (!got_path)
            return;
        if (!satisfied) {
            throw std::runtime_error("download paused: no active network connection — connect to Wi-Fi and retry");
        }
        if (is_cellular) {
            throw std::runtime_error(
                "download paused: cellular data is disabled by default — connect to unmetered Wi-Fi or pass --allow-metered");
        }
        if (is_expensive) {
            throw std::runtime_error(
                "download paused: Personal Hotspot / metered Wi-Fi detected (isExpensive=true) — connect to unmetered Wi-Fi or pass --allow-metered");
        }
        if (is_constrained) {
            throw std::runtime_error(
                "download paused: Low Data Mode is active (isConstrained=true) — connect to unmetered Wi-Fi or pass --allow-metered");
        }
    }
}

void fetch_https_file(const std::string &url, const fs::path &part, bool resumable, bool allow_metered) {
    enforce_unmetered_wifi_preflight(allow_metered);
    @autoreleasepool {
        NSString *ns_url_str = [NSString stringWithUTF8String:url.c_str()];
        NSURL *ns_url = ns_url_str ? [NSURL URLWithString:ns_url_str] : nil;
        if (!ns_url)
            throw std::runtime_error("invalid download URL: " + url);

        std::error_code ec;
        const uint64_t existing = (resumable && fs::is_regular_file(part, ec)) ? uint64_t(fs::file_size(part, ec)) : 0;

        NSURLSessionConfiguration *cfg = [NSURLSessionConfiguration ephemeralSessionConfiguration];
        cfg.URLCache = nil;
        cfg.HTTPCookieStorage = nil;
        cfg.requestCachePolicy = NSURLRequestReloadIgnoringLocalCacheData;
        cfg.allowsCellularAccess = allow_metered ? YES : NO;
        cfg.allowsExpensiveNetworkAccess = allow_metered ? YES : NO;
        cfg.allowsConstrainedNetworkAccess = allow_metered ? YES : NO;

        AneCliDownloadDelegate *delegate = [[AneCliDownloadDelegate alloc] init];
        delegate.runLoop = CFRunLoopGetCurrent();
        delegate.partPath = [NSString stringWithUTF8String:part.string().c_str()];
        delegate.resumeOffset = existing;

        NSURLSession *session = [NSURLSession sessionWithConfiguration:cfg
                                                              delegate:delegate
                                                         delegateQueue:[NSOperationQueue mainQueue]];
        NSMutableURLRequest *req = [NSMutableURLRequest requestWithURL:ns_url];
        [req setValue:@"identity" forHTTPHeaderField:@"Accept-Encoding"];
        if (existing > 0) {
            NSString *rangeHeader = [NSString stringWithFormat:@"bytes=%llu-", (unsigned long long)existing];
            [req setValue:rangeHeader forHTTPHeaderField:@"Range"];
        }

        NSURLSessionDataTask *task = [session dataTaskWithRequest:req];
        [task resume];
        while (!delegate.completed) {
            CFRunLoopRunInMode(kCFRunLoopDefaultMode, 86400.0, true);
        }
        [session finishTasksAndInvalidate];

        if (delegate.httpStatus == 416) {
            std::error_code rm_ec;
            fs::remove(part, rm_ec);
            throw std::runtime_error("download failed for " + url + ": HTTP 416 (removed corrupt partial file " +
                                     part.string() + "; retry 'ane-dictate download')");
        }
        if (delegate.failureMessage) {
            throw std::runtime_error("download failed for " + url + ": " +
                                     std::string(delegate.failureMessage.UTF8String));
        }
    }
}

constexpr bool ends_with(std::string_view s, std::string_view suffix) noexcept {
    return s.size() >= suffix.size() && s.substr(s.size() - suffix.size()) == suffix;
}

constexpr bool is_safe_revision(std::string_view rev) noexcept {
    if (rev.empty() || rev == "." || rev == "..")
        return false;
    for (const char ch : rev) {
        const unsigned char u = static_cast<unsigned char>(ch);
        if (u <= 0x20u || u >= 0x7fu || ch == '/' || ch == '\\' || ch == '?' || ch == '#')
            return false;
    }
    return true;
}

static_assert(is_safe_revision(cohere_ane_revision) && !is_safe_revision("../evil"));

// Rejects any symlink along `rel_path` strictly inside `root` (does not inspect ancestors above `root`, such as /var).
bool has_symlink_under_root(const fs::path &root, std::string_view rel_path) {
    fs::path cur = root;
    size_t start = 0;
    while (start < rel_path.size()) {
        const size_t slash = rel_path.find('/', start);
        const std::string_view seg =
            rel_path.substr(start, slash == std::string_view::npos ? rel_path.size() - start : slash - start);
        cur /= std::string(seg);
        std::error_code ec;
        const auto st = fs::symlink_status(cur, ec);
        if (!ec && st.type() == fs::file_type::symlink)
            return true;
        if (slash == std::string_view::npos)
            break;
        start = slash + 1;
    }
    return false;
}

bool manifest_entry_complete(std::string_view rel_path, const std::string &full_path) {
    if (ends_with(rel_path, ".safetensors"))
        return safetensors_complete(full_path);
    if (ends_with(rel_path, ".mil"))
        return mil_complete(full_path);
    if (rel_path == "cohere_vocab.json" || ends_with(rel_path, "/cohere_vocab.json"))
        return cohere_vocab_complete(full_path);
    return non_empty_file_complete(full_path);
}

std::string read_small_text_file(const fs::path &path, uint64_t max_bytes) {
    std::error_code ec;
    if (!fs::is_regular_file(path, ec))
        throw std::runtime_error("cannot open file: " + path.string());
    const uint64_t sz = fs::file_size(path, ec);
    if (ec || sz == 0 || sz > max_bytes)
        throw std::runtime_error("unexpected file size for " + path.string());
    std::ifstream f(path, std::ios::binary);
    if (!f)
        throw std::runtime_error("cannot read file: " + path.string());
    std::string out(size_t(sz), '\0');
    if (!f.read(out.data(), std::streamsize(sz)))
        throw std::runtime_error("I/O error reading " + path.string());
    return out;
}

// Removes any unlisted files, symlinks, or subdirectories left over in `stage_dir` from prior interrupted downloads
// without following symlinks, leaving only `allowed_files` and their parent directories.
void prune_unlisted_stage_entries(const fs::path &stage_dir, const std::unordered_set<std::string> &allowed_files) {
    std::unordered_set<std::string> allowed_dirs;
    for (const auto &rel : allowed_files) {
        fs::path p = fs::path(rel).parent_path();
        while (!p.empty() && p != ".") {
            allowed_dirs.insert(p.generic_string());
            p = p.parent_path();
        }
    }
    std::vector<fs::path> files_to_remove;
    std::vector<fs::path> dirs_to_remove;
    std::error_code ec;
    fs::recursive_directory_iterator it(stage_dir, fs::directory_options::none, ec);
    fs::recursive_directory_iterator end;
    while (!ec && it != end) {
        const fs::path full = it->path();
        std::error_code st_ec;
        const fs::file_status st = fs::symlink_status(full, st_ec);
        const std::string rel = full.lexically_relative(stage_dir).generic_string();
        if (!st_ec) {
            if (st.type() == fs::file_type::directory) {
                if (allowed_dirs.find(rel) == allowed_dirs.end()) {
                    dirs_to_remove.push_back(full);
                    it.disable_recursion_pending();
                }
            } else if (allowed_files.find(rel) == allowed_files.end()) {
                files_to_remove.push_back(full);
            }
        }
        it.increment(ec);
    }
    for (const auto &p : files_to_remove) {
        std::error_code rm_ec;
        fs::remove(p, rm_ec);
    }
    std::sort(dirs_to_remove.begin(), dirs_to_remove.end(),
              [](const fs::path &a, const fs::path &b) { return a.native().size() > b.native().size(); });
    for (const auto &d : dirs_to_remove) {
        std::error_code rm_ec;
        fs::remove_all(d, rm_ec);
    }
}

void verify_manifest_entries_impl(const std::string &bundle_dir, const BundleManifest &manifest,
                                  std::optional<Precision> expected_precision, bool verify_sha256) {
    const fs::path root(bundle_dir);
    std::error_code ec;
    if (!fs::is_directory(root, ec))
        throw std::runtime_error("bundle verification failed: missing directory " + bundle_dir);
    if (expected_precision.has_value() && manifest.precision != *expected_precision) {
        throw std::runtime_error(std::string("bundle verification failed: manifest precision '") +
                                 precision_name(manifest.precision) + "' does not match expected '" +
                                 precision_name(*expected_precision) + "'");
    }
    if (manifest.files.empty())
        throw std::runtime_error("bundle verification failed: manifest contains no files");

    for (const auto &entry : manifest.files) {
        if (!is_safe_manifest_rel_path(entry.rel_path))
            throw std::runtime_error("bundle verification failed: unsafe relative path '" + entry.rel_path + "'");
        if (entry.bytes == 0 || !is_valid_sha256_hex(entry.sha256))
            throw std::runtime_error("bundle verification failed: invalid metadata for '" + entry.rel_path + "'");
        if (has_symlink_under_root(root, entry.rel_path))
            throw std::runtime_error("bundle verification failed: symlink not permitted at '" + entry.rel_path + "'");
        const fs::path p = root / entry.rel_path;
        if (!fs::is_regular_file(p, ec))
            throw std::runtime_error("bundle verification failed: missing required file '" + entry.rel_path + "'");
        const uint64_t actual_bytes = fs::file_size(p, ec);
        if (ec || actual_bytes != entry.bytes) {
            throw std::runtime_error("bundle verification failed: size mismatch for '" + entry.rel_path +
                                     "' (expected " + std::to_string(entry.bytes) + " bytes, got " +
                                     std::to_string(actual_bytes) + ")");
        }
        if (!manifest_entry_complete(entry.rel_path, p.string())) {
            throw std::runtime_error("bundle verification failed: structurally invalid file '" + entry.rel_path + "'");
        }
        if (verify_sha256) {
            const std::string actual_sha = sha256_file(p.string());
            if (actual_sha != entry.sha256) {
                throw std::runtime_error("bundle verification failed: SHA-256 mismatch for '" + entry.rel_path +
                                         "' (expected " + entry.sha256 + ", got " + actual_sha + ")");
            }
        }
    }

    const auto info = inspect_coreml_bundle(bundle_dir);
    if (!info.has_value() || info->family != manifest.family || info->stage_count != manifest.stages) {
        throw std::runtime_error("bundle verification failed: bundle topology under " + bundle_dir +
                                 " does not match manifest");
    }
}

} // namespace

namespace {
constexpr std::optional<std::string_view> cohere_remote_subdir_view(CohereBundleVariant variant,
                                                                    Precision precision) noexcept {
    switch (variant) {
    case CohereBundleVariant::full_2b:
        return coreml_subdir_name(precision);
    case CohereBundleVariant::nano:
        if (precision == Precision::q4)
            return std::string_view("nano/coreml_q4");
        return std::nullopt;
    }
    return std::nullopt;
}
static_assert(cohere_remote_subdir_view(CohereBundleVariant::full_2b, Precision::q8) == "coreml_q8" &&
              cohere_remote_subdir_view(CohereBundleVariant::nano, Precision::q4) == "nano/coreml_q4" &&
              !cohere_remote_subdir_view(CohereBundleVariant::nano, Precision::q8).has_value());
} // namespace

std::string cohere_bundle_remote_subdir(CohereBundleVariant variant, Precision precision) {
    if (const auto sub = cohere_remote_subdir_view(variant, precision))
        return std::string(*sub);
    if (variant == CohereBundleVariant::nano)
        throw std::invalid_argument("Cohere Transcribe 2.0 Nano is hosted only as q4 (nano/coreml_q4)");
    throw std::invalid_argument("unknown Cohere bundle variant");
}

std::string cohere_base_url(CohereBundleVariant variant, Precision precision, std::string_view revision) {
    if (!is_safe_revision(revision))
        throw std::invalid_argument("invalid Hugging Face revision: '" + std::string(revision) + "'");
    return std::string("https://huggingface.co/") + cohere_ane_repo + "/resolve/" + std::string(revision) + "/" +
           cohere_bundle_remote_subdir(variant, precision) + "/";
}

std::string sha256_file(const std::string &path) {
    std::ifstream file(path, std::ios::binary);
    if (!file)
        throw std::runtime_error("sha256_file: cannot open " + path);
    Sha256 hasher;
    std::vector<uint8_t> chunk(1 << 20);
    while (file) {
        file.read(reinterpret_cast<char *>(chunk.data()), std::streamsize(chunk.size()));
        const auto got = file.gcount();
        if (got > 0)
            hasher.update(chunk.data(), size_t(got));
    }
    if (file.bad())
        throw std::runtime_error("sha256_file: I/O error reading " + path);
    return hasher.hex_digest();
}

bool exclude_from_backup(const std::string &path) {
    @autoreleasepool {
        NSString *ns_path = [NSString stringWithUTF8String:path.c_str()];
        if (!ns_path)
            return false;
        NSURL *url = [NSURL fileURLWithPath:ns_path];
        NSError *err = nil;
        return [url setResourceValue:@YES forKey:NSURLIsExcludedFromBackupKey error:&err] == YES;
    }
}

bool safetensors_complete(const std::string &path) {
    static_assert(__BYTE_ORDER__ == __ORDER_LITTLE_ENDIAN__, "safetensors header length requires little-endian host");
    std::error_code ec;
    const auto size = fs::file_size(path, ec);
    std::ifstream file(path, std::ios::binary);
    if (ec || !file || size < 8)
        return false;
    uint64_t header_len = 0;
    if (!file.read(reinterpret_cast<char *>(&header_len), sizeof(header_len)))
        return false;
    if (header_len < 2 || header_len > ane_io::max_safetensors_header_bytes || header_len > size - 8)
        return false;
    std::string header(size_t(header_len), '\0');
    if (!file.read(header.data(), std::streamsize(header.size())))
        return false;
    const size_t data_bytes = size_t(size - 8 - header_len);
    try {
        const auto tensors = ane_io::parse_safetensors_header(header, data_bytes, path);
        if (tensors.empty())
            return false;
        size_t max_end = 0;
        for (const auto &[name, entry] : tensors)
            max_end = std::max(max_end, entry.end);
        return max_end == data_bytes;
    } catch (...) {
        return false;
    }
}

bool cohere_vocab_complete(const std::string &path) {
    std::error_code ec;
    const auto sz = fs::file_size(path, ec);
    if (ec || sz < 16 || sz > (32u << 20))
        return false;
    std::ifstream file(path, std::ios::binary);
    if (!file)
        return false;
    const std::string text((std::istreambuf_iterator<char>(file)), std::istreambuf_iterator<char>());
    if (text.size() != sz || text.find('\0') != std::string::npos)
        return false;
    const std::string_view trimmed = trim(text);
    if (trimmed.size() < 2 || trimmed.front() != '{' || trimmed.back() != '}')
        return false;
    return trimmed.find("\"pieces\"") != std::string_view::npos;
}

bool mil_complete(const std::string &path) {
    std::error_code ec;
    const auto sz = fs::file_size(path, ec);
    if (ec || sz < 16)
        return false;
    std::ifstream file(path, std::ios::binary);
    if (!file)
        return false;
    char head[16]{};
    if (!file.read(head, 8))
        return false;
    return std::string_view(head, 8) == "program(";
}

bool non_empty_file_complete(const std::string &path) {
    std::error_code ec;
    return fs::is_regular_file(path, ec) && fs::file_size(path, ec) > 0 && !ec;
}

void verify_bundle_against_manifest(const std::string &bundle_dir, const BundleManifest &manifest,
                                    std::optional<Precision> expected_precision) {
    verify_manifest_entries_impl(bundle_dir, manifest, expected_precision, /*verify_sha256=*/true);
}

bool cohere_bundle_complete(const std::string &bundle_dir, Precision precision) {
    try {
        const fs::path manifest_path = fs::path(bundle_dir) / "bundle_manifest.json";
        if (has_symlink_under_root(fs::path(bundle_dir), "bundle_manifest.json"))
            return false;
        const std::string text = read_small_text_file(manifest_path, 4ULL << 20);
        const BundleManifest manifest = parse_bundle_manifest(text);
        if (manifest.precision != precision)
            return false;
        verify_manifest_entries_impl(bundle_dir, manifest, precision, /*verify_sha256=*/false);
        return true;
    } catch (...) {
        return false;
    }
}

void promote_staged_bundle_dir(const std::string &stage_dir_str, const std::string &final_dir_str) {
    const fs::path stage_dir(stage_dir_str);
    const fs::path final_dir(final_dir_str);
    std::error_code ec;
    if (!fs::is_directory(stage_dir, ec))
        throw std::runtime_error("promote_staged_bundle_dir: missing stage directory " + stage_dir_str);
    const fs::path parent = final_dir.parent_path();
    if (!parent.empty())
        fs::create_directories(parent);

    const fs::path backup_dir = parent / (".replacing_" + final_dir.filename().string());
    if (fs::exists(backup_dir, ec))
        fs::remove_all(backup_dir, ec);

    bool moved_old = false;
    if (fs::exists(final_dir, ec)) {
        fs::rename(final_dir, backup_dir);
        moved_old = true;
    }
    try {
        fs::rename(stage_dir, final_dir);
    } catch (...) {
        if (moved_old) {
            std::error_code restore_ec;
            fs::rename(backup_dir, final_dir, restore_ec);
        }
        throw;
    }
    if (moved_old)
        fs::remove_all(backup_dir, ec);
    (void)exclude_from_backup(final_dir.string());
}

void download_cohere_coreml(const std::string &dir_str, CohereBundleVariant variant, Precision precision,
                            bool allow_metered, std::string_view revision) {
    const std::string remote_subdir = cohere_bundle_remote_subdir(variant, precision);
    const std::string base = cohere_base_url(variant, precision, revision);
    const std::string local_subdir = coreml_subdir_name(precision);
    const fs::path root(dir_str);
    const fs::path final_dir = root / local_subdir;
    fs::create_directories(root);
    (void)exclude_from_backup(root.string());

    if (cohere_bundle_complete(final_dir.string(), precision)) {
        (void)exclude_from_backup(final_dir.string());
        std::printf("ok  %s (already there)\n", final_dir.c_str());
        return;
    }

    const fs::path stage_dir = root / (".downloading_" + local_subdir);
    fs::create_directories(stage_dir);
    (void)exclude_from_backup(stage_dir.string());

    // Fetch and strictly validate bundle_manifest.json before touching any payload files.
    const fs::path manifest_part = stage_dir / "bundle_manifest.json.part";
    const fs::path manifest_dest = stage_dir / "bundle_manifest.json";
    std::printf("downloading %s/bundle_manifest.json -> %s\n", remote_subdir.c_str(), final_dir.c_str());
    fetch_https_file(base + "bundle_manifest.json", manifest_part, /*resumable=*/false, allow_metered);
    BundleManifest manifest{};
    try {
        const std::string manifest_text = read_small_text_file(manifest_part, 4ULL << 20);
        manifest = parse_bundle_manifest(manifest_text);
        if (manifest.precision != precision) {
            throw std::runtime_error(std::string("bundle_manifest.json: precision '") +
                                     precision_name(manifest.precision) + "' does not match requested '" +
                                     precision_name(precision) + "'");
        }
    } catch (...) {
        std::error_code rm_ec;
        fs::remove(manifest_part, rm_ec);
        throw;
    }
    fs::rename(manifest_part, manifest_dest);
    (void)exclude_from_backup(manifest_dest.string());

    for (const auto &entry : manifest.files) {
        const fs::path dest = stage_dir / entry.rel_path;
        fs::create_directories(dest.parent_path());
        const auto verified = [&](const fs::path &candidate) {
            std::error_code ec;
            if (fs::symlink_status(candidate, ec).type() == fs::file_type::symlink)
                return false;
            return fs::is_regular_file(candidate, ec) && fs::file_size(candidate, ec) == entry.bytes &&
                   manifest_entry_complete(entry.rel_path, candidate.string()) &&
                   sha256_file(candidate.string()) == entry.sha256;
        };
        if (verified(dest)) {
            std::printf("ok  %s/%s (cached in stage)\n", remote_subdir.c_str(), entry.rel_path.c_str());
            continue;
        }
        const fs::path part = fs::path(dest.string() + ".part");
        if (!verified(part)) {
            std::error_code ec;
            if (fs::is_regular_file(part, ec) && fs::file_size(part, ec) >= entry.bytes)
                fs::remove(part, ec);
            const bool resumable = entry.bytes >= (1ULL << 20);
            std::printf("downloading %s/%s -> %s\n", remote_subdir.c_str(), entry.rel_path.c_str(), final_dir.c_str());
            fetch_https_file(base + entry.rel_path, part, resumable, allow_metered);
            const uint64_t actual_bytes = fs::is_regular_file(part, ec) ? uint64_t(fs::file_size(part, ec)) : 0ULL;
            if (ec || actual_bytes != entry.bytes || !manifest_entry_complete(entry.rel_path, part.string())) {
                fs::remove(part, ec);
                throw std::runtime_error(remote_subdir + "/" + entry.rel_path +
                                         ": incomplete or size-mismatched download (expected " +
                                         std::to_string(entry.bytes) + " bytes, got " + std::to_string(actual_bytes) +
                                         "); retry 'ane-dictate download'");
            }
            const std::string actual_sha = sha256_file(part.string());
            if (actual_sha != entry.sha256) {
                fs::remove(part, ec);
                throw std::runtime_error(remote_subdir + "/" + entry.rel_path + ": SHA-256 mismatch (expected " +
                                         entry.sha256 + ", got " + actual_sha + ")");
            }
        }
        fs::rename(part, dest);
        (void)exclude_from_backup(dest.string());
    }

    // Prune any unlisted leftover files/dirs (e.g. stale stages or .part files from an earlier manifest) before
    // verifying bundle topology and promoting atomically.
    std::unordered_set<std::string> allowed_files;
    allowed_files.reserve(manifest.files.size() + 1);
    allowed_files.insert("bundle_manifest.json");
    for (const auto &entry : manifest.files)
        allowed_files.insert(entry.rel_path);
    prune_unlisted_stage_entries(stage_dir, allowed_files);

    // Final topology/size/symlink verification before atomic swap (every file's SHA-256 was verified above).
    verify_manifest_entries_impl(stage_dir.string(), manifest, precision, /*verify_sha256=*/false);
    promote_staged_bundle_dir(stage_dir.string(), final_dir.string());
    std::printf("ok  %s (%zu files sha256 verified)\n", final_dir.c_str(), manifest.files.size());
}
} // namespace dictate
