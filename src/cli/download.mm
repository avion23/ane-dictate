#include "cli/download.hpp"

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

// Exact FIPS 180-4 SHA-256 (zero external/deprecated SDK dependencies).
class Sha256 {
    uint32_t state_[8] = {0x6a09e667u, 0xbb67ae85u, 0x3c6ef372u, 0xa54ff53au,
                          0x510e527fu, 0x9b05688cu, 0x1f83d9abu, 0x5be0cd19u};
    uint64_t total_bytes_ = 0;
    uint8_t buf_[64]{};
    size_t buf_len_ = 0;

    static constexpr uint32_t rotr(uint32_t x, unsigned n) noexcept { return (x >> n) | (x << (32 - n)); }

    void compress(const uint8_t block[64]) noexcept {
        static constexpr uint32_t k[64] = {
            0x428a2f98u, 0x71374491u, 0xb5c0fbcfu, 0xe9b5dba5u, 0x3956c25bu, 0x59f111f1u, 0x923f82a4u, 0xab1c5ed5u,
            0xd807aa98u, 0x12835b01u, 0x243185beu, 0x550c7dc3u, 0x72be5d74u, 0x80deb1feu, 0x9bdc06a7u, 0xc19bf174u,
            0xe49b69c1u, 0xefbe4786u, 0x0fc19dc6u, 0x240ca1ccu, 0x2de92c6fu, 0x4a7484aau, 0x5cb0a9dcu, 0x76f988dau,
            0x983e5152u, 0xa831c66du, 0xb00327c8u, 0xbf597fc7u, 0xc6e00bf3u, 0xd5a79147u, 0x06ca6351u, 0x14292967u,
            0x27b70a85u, 0x2e1b2138u, 0x4d2c6dfcu, 0x53380d13u, 0x650a7354u, 0x766a0abbu, 0x81c2c92eu, 0x92722c85u,
            0xa2bfe8a1u, 0xa81a664bu, 0xc24b8b70u, 0xc76c51a3u, 0xd192e819u, 0xd6990624u, 0xf40e3585u, 0x106aa070u,
            0x19a4c116u, 0x1e376c08u, 0x2748774cu, 0x34b0bcb5u, 0x391c0cb3u, 0x4ed8aa4au, 0x5b9cca4fu, 0x682e6ff3u,
            0x748f82eeu, 0x78a5636fu, 0x84c87814u, 0x8cc70208u, 0x90befffau, 0xa4506cebu, 0xbef9a3f7u,
            0xc67178f2u};
        uint32_t w[64];
        for (int i = 0; i < 16; ++i) {
            w[i] = (uint32_t(block[i * 4]) << 24) | (uint32_t(block[i * 4 + 1]) << 16) |
                   (uint32_t(block[i * 4 + 2]) << 8) | uint32_t(block[i * 4 + 3]);
        }
        for (int i = 16; i < 64; ++i) {
            const uint32_t s0 = rotr(w[i - 15], 7) ^ rotr(w[i - 15], 18) ^ (w[i - 15] >> 3);
            const uint32_t s1 = rotr(w[i - 2], 17) ^ rotr(w[i - 2], 19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16] + s0 + w[i - 7] + s1;
        }
        uint32_t a = state_[0], b = state_[1], c = state_[2], d = state_[3];
        uint32_t e = state_[4], f = state_[5], g = state_[6], h = state_[7];
        for (int i = 0; i < 64; ++i) {
            const uint32_t S1 = rotr(e, 6) ^ rotr(e, 11) ^ rotr(e, 25);
            const uint32_t ch = (e & f) ^ ((~e) & g);
            const uint32_t temp1 = h + S1 + ch + k[i] + w[i];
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
    void update(const uint8_t *data, size_t len) noexcept {
        total_bytes_ += len;
        size_t offset = 0;
        if (buf_len_ > 0) {
            const size_t take = std::min(len, 64 - buf_len_);
            std::memcpy(buf_ + buf_len_, data, take);
            buf_len_ += take;
            offset += take;
            if (buf_len_ == 64) {
                compress(buf_);
                buf_len_ = 0;
            }
        }
        while (offset + 64 <= len) {
            compress(data + offset);
            offset += 64;
        }
        if (offset < len) {
            buf_len_ = len - offset;
            std::memcpy(buf_, data + offset, buf_len_);
        }
    }

    std::string hex_digest() noexcept {
        const uint64_t bit_len = total_bytes_ * 8ULL;
        const uint8_t one = 0x80u;
        update(&one, 1);
        const uint8_t zero = 0x00u;
        while (buf_len_ != 56)
            update(&zero, 1);
        uint8_t len_be[8];
        for (int i = 0; i < 8; ++i)
            len_be[i] = uint8_t((bit_len >> ((7 - i) * 8)) & 0xffu);
        update(len_be, 8);
        static constexpr char hex[] = "0123456789abcdef";
        std::string out(64, '0');
        for (int i = 0; i < 8; ++i) {
            for (int b = 0; b < 4; ++b) {
                const uint8_t byte = uint8_t((state_[i] >> ((3 - b) * 8)) & 0xffu);
                out[size_t(i * 8 + b * 2)] = hex[byte >> 4];
                out[size_t(i * 8 + b * 2 + 1)] = hex[byte & 0x0fu];
            }
        }
        return out;
    }
};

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
        const auto deadline = CFAbsoluteTimeGetCurrent() + 2.0;
        while (!got_path && CFAbsoluteTimeGetCurrent() < deadline) {
            CFRunLoopRunInMode(kCFRunLoopDefaultMode, 0.05, true);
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
            CFRunLoopRunInMode(kCFRunLoopDefaultMode, 0.25, true);
        }
        [session finishTasksAndInvalidate];

        if (delegate.failureMessage) {
            throw std::runtime_error("download failed for " + url + ": " +
                                     std::string(delegate.failureMessage.UTF8String));
        }
    }
}

} // namespace

std::string parakeet_base_url(bool stock) {
    if (stock) {
        return std::string("https://huggingface.co/mlx-community/parakeet-tdt-0.6b-v3/resolve/") +
               parakeet_stock_revision + "/";
    }
    return std::string("https://huggingface.co/avion23/parakeet-tdt-0.6b-v3-ane/resolve/") + parakeet_tuned_revision +
           "/";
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
    if (header_len < 2 || header_len > (100u << 20) || header_len > size - 8)
        return false;
    std::string header(size_t(header_len), '\0');
    if (!file.read(header.data(), std::streamsize(header.size())) || header.front() != '{')
        return false;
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

void download_parakeet(const std::string &dir_str, bool stock, bool allow_metered) {
    struct Asset {
        const char *name;
        const char *expected_sha256;
        bool (*complete)(const std::string &path);
        bool resumable;
    };
    const std::string base = parakeet_base_url(stock);
    const Asset assets[] = {
        {"model.safetensors", stock ? parakeet_stock_safetensors_sha256 : parakeet_tuned_safetensors_sha256,
         safetensors_complete, true},
        {"tokenizer.vocab", parakeet_vocab_sha256, vocab_complete, false},
    };
    const fs::path dir(dir_str);
    fs::create_directories(dir);
    (void)exclude_from_backup(dir.string());

    for (const auto &asset : assets) {
        const fs::path dest = dir / asset.name;
        if (asset.complete(dest.string())) {
            (void)exclude_from_backup(dest.string());
            std::printf("ok  %s (already there)\n", dest.c_str());
            continue;
        }
        const fs::path part = dir / (std::string(asset.name) + ".part");
        const auto part_verified = [&]() {
            return asset.complete(part.string()) && sha256_file(part.string()) == asset.expected_sha256;
        };
        if (!part_verified()) {
            if (asset.complete(part.string())) {
                // Complete structure with wrong SHA-256 cannot be repaired by Range resume.
                fs::remove(part);
            }
            std::printf("downloading %s -> %s\n", asset.name, dest.c_str());
            fetch_https_file(base + asset.name, part, asset.resumable, allow_metered);
            if (!asset.complete(part.string())) {
                fs::remove(part);
                throw std::runtime_error(std::string(asset.name) + ": the download is not a complete file; removed " +
                                         part.string() + ", retry the download");
            }
            const std::string actual_sha = sha256_file(part.string());
            if (actual_sha != asset.expected_sha256) {
                fs::remove(part);
                throw std::runtime_error(std::string(asset.name) + ": SHA-256 mismatch (expected " +
                                         asset.expected_sha256 + ", got " + actual_sha + "); removed " + part.string());
            }
        }
        (void)exclude_from_backup(part.string());
        fs::rename(part, dest);
        (void)exclude_from_backup(dest.string());
        std::printf("ok  %s (sha256 verified)\n", dest.c_str());
    }
}
} // namespace dictate
