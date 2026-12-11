#include "asr/bundle_manifest.hpp"

#include <algorithm>
#include <cctype>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <limits>
#include <stdexcept>
#include <string_view>

namespace dictate {
namespace {
namespace fs = std::filesystem;

const char *prec_tag(Precision p) noexcept {
    switch (p) {
    case Precision::q8:
        return "q8";
    case Precision::q4:
        return "q4";
    }
    return "q4";
}

bool has_compiled_mlmodelc_payload(const fs::path &mlmodelc_dir) {
    std::error_code ec;
    if (!fs::is_directory(mlmodelc_dir, ec))
        return false;
    return fs::is_regular_file(mlmodelc_dir / "model.mil", ec) ||
           fs::is_regular_file(mlmodelc_dir / "coremldata.bin", ec);
}

struct StageScan {
    size_t contiguous = 0;
    bool has_gap_or_orphan = false;
};

StageScan scan_stages(const fs::path &dir, int cap) {
    StageScan res{};
    const std::string suffix = "_t" + std::to_string(cap) + ".mlmodelc";
    bool ended = false;
    for (size_t s = 0; s < 32; ++s) {
        const fs::path stage_dir = dir / ("encoder_s" + std::to_string(s) + suffix);
        std::error_code ec;
        const bool exists = fs::exists(stage_dir, ec);
        const bool valid = exists && has_compiled_mlmodelc_payload(stage_dir);
        if (exists && !valid) {
            res.has_gap_or_orphan = true;
        }
        if (!ended) {
            if (valid) {
                ++res.contiguous;
            } else {
                ended = true;
            }
        } else if (exists) {
            res.has_gap_or_orphan = true;
        }
    }
    return res;
}

size_t find_json_value_start(std::string_view json, std::string_view key) {
    const std::string needle = "\"" + std::string(key) + "\"";
    size_t pos = 0;
    while ((pos = json.find(needle, pos)) != std::string_view::npos) {
        size_t i = pos + needle.size();
        while (i < json.size() && std::isspace(static_cast<unsigned char>(json[i])))
            ++i;
        if (i < json.size() && json[i] == ':') {
            ++i;
            while (i < json.size() && std::isspace(static_cast<unsigned char>(json[i])))
                ++i;
            return i;
        }
        pos += needle.size();
    }
    return std::string_view::npos;
}

std::optional<std::string> extract_json_string_field(std::string_view json, std::string_view key) {
    const size_t i = find_json_value_start(json, key);
    if (i == std::string_view::npos || i >= json.size() || json[i] != '"')
        return std::nullopt;
    std::string out;
    for (size_t j = i + 1; j < json.size(); ++j) {
        if (json[j] == '\\' && j + 1 < json.size()) {
            out.push_back(json[++j]);
            continue;
        }
        if (json[j] == '"')
            return out;
        out.push_back(json[j]);
    }
    return std::nullopt;
}

std::optional<size_t> extract_json_size_field(std::string_view json, std::string_view key) {
    const size_t i = find_json_value_start(json, key);
    if (i == std::string_view::npos || i >= json.size() || !std::isdigit(static_cast<unsigned char>(json[i])))
        return std::nullopt;
    size_t val = 0;
    for (size_t j = i; j < json.size() && std::isdigit(static_cast<unsigned char>(json[j])); ++j) {
        val = val * 10 + size_t(json[j] - '0');
    }
    return val;
}

fs::path find_file_in_bundle_or_parent(const fs::path &bundle_dir, const fs::path &root_dir,
                                       std::initializer_list<const char *> names) {
    std::error_code ec;
    for (const char *name : names) {
        if (fs::is_regular_file(bundle_dir / name, ec))
            return bundle_dir / name;
        if (root_dir != bundle_dir && fs::is_regular_file(root_dir / name, ec))
            return root_dir / name;
    }
    return {};
}

std::optional<BundleInfo> inspect_single_dir(const fs::path &bundle_dir, const fs::path &root_dir) {
    std::error_code ec;
    if (!fs::is_directory(bundle_dir, ec))
        return std::nullopt;

    bool manifest_present = false;
    std::optional<ModelFamily> manifest_family;
    std::optional<size_t> manifest_stages;
    const fs::path manifest_path = bundle_dir / "bundle_manifest.json";
    if (fs::is_regular_file(manifest_path, ec)) {
        std::ifstream f(manifest_path);
        if (f) {
            const std::string text((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
            manifest_stages = extract_json_size_field(text, "stages");
            if (const auto fam = extract_json_string_field(text, "model_family")) {
                if (*fam == "cohere" || *fam == "cohere_asr_v2") {
                    manifest_family = ModelFamily::cohere;
                    manifest_present = true;
                } else if (*fam == "parakeet" || *fam == "parakeet_tdt") {
                    manifest_family = ModelFamily::parakeet;
                    manifest_present = true;
                }
            }
        }
    }

    const fs::path cohere_vocab = find_file_in_bundle_or_parent(bundle_dir, root_dir, {"cohere_vocab.json"});
    const fs::path parakeet_vocab = find_file_in_bundle_or_parent(bundle_dir, root_dir, {"tokenizer.vocab"});
    const fs::path head =
        find_file_in_bundle_or_parent(bundle_dir, root_dir, {"cpu_head.safetensors", "model.safetensors"});

    const StageScan scan_112 = scan_stages(bundle_dir, 112);
    const StageScan scan_32 = scan_stages(bundle_dir, 32);
    const bool has_single_112 = has_compiled_mlmodelc_payload(bundle_dir / "encoder_t112.mlmodelc");
    const bool has_single_32 = has_compiled_mlmodelc_payload(bundle_dir / "encoder_t32.mlmodelc");
    const bool has_shared = has_compiled_mlmodelc_payload(bundle_dir / "encoder.mlmodelc");

    ModelFamily family = ModelFamily::parakeet;
    if (manifest_family.has_value()) {
        family = *manifest_family;
    } else if (!cohere_vocab.empty() || scan_112.contiguous >= 2 || scan_112.has_gap_or_orphan) {
        family = ModelFamily::cohere;
    }

    if (head.empty())
        return std::nullopt;

    BundleInfo info{};
    info.family = family;
    info.bundle_dir = bundle_dir.string();
    info.head_path = head.string();
    info.from_manifest = manifest_present;

    if (family == ModelFamily::cohere) {
        if (cohere_vocab.empty())
            return std::nullopt;
        info.vocab_path = cohere_vocab.string();
        if (manifest_stages.has_value()) {
            if (*manifest_stages == 0)
                return std::nullopt;
            if (*manifest_stages == 1) {
                if (!has_single_112)
                    return std::nullopt;
                info.layout = has_single_32 ? EncoderLayout::dual_bucket : EncoderLayout::single_bucket;
                info.stage_count = 1;
                info.has_t112_bucket = true;
                info.has_t32_bucket = has_single_32;
                return info;
            }
            if (scan_112.has_gap_or_orphan || scan_112.contiguous != *manifest_stages)
                return std::nullopt;
            info.layout = EncoderLayout::staged_chain;
            info.stage_count = *manifest_stages;
            info.has_t112_bucket = true;
            info.has_t32_bucket = (!scan_32.has_gap_or_orphan && scan_32.contiguous == *manifest_stages);
            return info;
        }
        if (scan_112.has_gap_or_orphan)
            return std::nullopt;
        if (scan_112.contiguous >= 2) {
            info.layout = EncoderLayout::staged_chain;
            info.stage_count = scan_112.contiguous;
            info.has_t112_bucket = true;
            info.has_t32_bucket = (!scan_32.has_gap_or_orphan && scan_32.contiguous == scan_112.contiguous);
            return info;
        }
        if (scan_112.contiguous == 1)
            return std::nullopt; // partial multi-stage bundle (s0 alone without s1)
        if (has_single_112) {
            info.layout = has_single_32 ? EncoderLayout::dual_bucket : EncoderLayout::single_bucket;
            info.stage_count = 1;
            info.has_t112_bucket = true;
            info.has_t32_bucket = has_single_32;
            return info;
        }
        return std::nullopt;
    }

    // Parakeet family: requires tokenizer.vocab + shared encoder.mlmodelc or encoder_t112.mlmodelc.
    if (parakeet_vocab.empty())
        return std::nullopt;
    if (manifest_stages.has_value() && *manifest_stages != 1)
        return std::nullopt;
    info.vocab_path = parakeet_vocab.string();
    if (has_shared) {
        info.layout = EncoderLayout::shared_enumerated;
        info.has_shared_encoder = true;
        info.has_t32_bucket = true;
        info.has_t112_bucket = true;
        info.stage_count = 1;
        return info;
    }
    if (has_single_112) {
        info.layout = has_single_32 ? EncoderLayout::dual_bucket : EncoderLayout::single_bucket;
        info.has_shared_encoder = false;
        info.has_t112_bucket = true;
        info.has_t32_bucket = has_single_32;
        info.stage_count = 1;
        return info;
    }
    return std::nullopt;
}

class ManifestJsonParser {
    std::string_view src_;
    size_t pos_ = 0;
    static constexpr int max_depth_ = 32;

    void skip_ws() noexcept {
        while (pos_ < src_.size()) {
            const char ch = src_[pos_];
            if (ch == ' ' || ch == '\t' || ch == '\r' || ch == '\n')
                ++pos_;
            else
                break;
        }
    }

    char peek() const noexcept { return pos_ < src_.size() ? src_[pos_] : '\0'; }

    void expect_char(char expected, const char *ctx) {
        skip_ws();
        if (pos_ >= src_.size() || src_[pos_] != expected)
            throw std::runtime_error(std::string("bundle_manifest.json: expected '") + expected + "' " + ctx);
        ++pos_;
    }

    static uint32_t hex_digit(char ch) {
        if (ch >= '0' && ch <= '9')
            return uint32_t(ch - '0');
        if (ch >= 'a' && ch <= 'f')
            return uint32_t(10 + ch - 'a');
        if (ch >= 'A' && ch <= 'F')
            return uint32_t(10 + ch - 'A');
        throw std::runtime_error("bundle_manifest.json: invalid \\uXXXX hex escape");
    }

    static void append_utf8(std::string &out, uint32_t cp) {
        if (cp <= 0x7Fu) {
            out.push_back(char(cp));
        } else if (cp <= 0x7FFu) {
            out.push_back(char(0xC0u | (cp >> 6)));
            out.push_back(char(0x80u | (cp & 0x3Fu)));
        } else {
            out.push_back(char(0xE0u | (cp >> 12)));
            out.push_back(char(0x80u | ((cp >> 6) & 0x3Fu)));
            out.push_back(char(0x80u | (cp & 0x3Fu)));
        }
    }

  public:
    explicit ManifestJsonParser(std::string_view src) noexcept : src_(src) {}

    bool at_end() {
        skip_ws();
        return pos_ == src_.size();
    }

    std::string parse_string() {
        expect_char('"', "at start of JSON string");
        std::string out;
        while (pos_ < src_.size()) {
            const char ch = src_[pos_++];
            if (ch == '"')
                return out;
            if (static_cast<unsigned char>(ch) < 0x20u)
                throw std::runtime_error("bundle_manifest.json: unescaped control character in string");
            if (ch != '\\') {
                out.push_back(ch);
                continue;
            }
            if (pos_ >= src_.size())
                throw std::runtime_error("bundle_manifest.json: unterminated escape sequence");
            const char esc = src_[pos_++];
            switch (esc) {
            case '"':
            case '\\':
            case '/':
                out.push_back(esc);
                break;
            case 'b':
                out.push_back('\b');
                break;
            case 'f':
                out.push_back('\f');
                break;
            case 'n':
                out.push_back('\n');
                break;
            case 'r':
                out.push_back('\r');
                break;
            case 't':
                out.push_back('\t');
                break;
            case 'u': {
                if (pos_ + 4 > src_.size())
                    throw std::runtime_error("bundle_manifest.json: truncated \\uXXXX escape");
                const uint32_t cp = (hex_digit(src_[pos_]) << 12) | (hex_digit(src_[pos_ + 1]) << 8) |
                                    (hex_digit(src_[pos_ + 2]) << 4) | hex_digit(src_[pos_ + 3]);
                pos_ += 4;
                append_utf8(out, cp);
                break;
            }
            default:
                throw std::runtime_error("bundle_manifest.json: unsupported escape sequence");
            }
        }
        throw std::runtime_error("bundle_manifest.json: unterminated JSON string");
    }

    uint64_t parse_u64() {
        skip_ws();
        if (pos_ >= src_.size() || !std::isdigit(static_cast<unsigned char>(src_[pos_])))
            throw std::runtime_error("bundle_manifest.json: expected unsigned integer");
        if (src_[pos_] == '0' && pos_ + 1 < src_.size() && std::isdigit(static_cast<unsigned char>(src_[pos_ + 1])))
            throw std::runtime_error("bundle_manifest.json: leading zero in integer");
        uint64_t val = 0;
        while (pos_ < src_.size() && std::isdigit(static_cast<unsigned char>(src_[pos_]))) {
            const uint64_t d = uint64_t(src_[pos_++] - '0');
            if (val > (std::numeric_limits<uint64_t>::max() - d) / 10ULL)
                throw std::runtime_error("bundle_manifest.json: integer overflow");
            val = val * 10ULL + d;
        }
        if (pos_ < src_.size() && (src_[pos_] == '.' || src_[pos_] == 'e' || src_[pos_] == 'E'))
            throw std::runtime_error("bundle_manifest.json: expected integer, got floating-point number");
        return val;
    }

    void skip_value(int depth = 0) {
        if (depth > max_depth_)
            throw std::runtime_error("bundle_manifest.json: JSON nesting exceeds limit");
        skip_ws();
        if (pos_ >= src_.size())
            throw std::runtime_error("bundle_manifest.json: unexpected end of JSON");
        const char ch = src_[pos_];
        if (ch == '"') {
            (void)parse_string();
            return;
        }
        if (ch == '{') {
            ++pos_;
            skip_ws();
            if (peek() == '}') {
                ++pos_;
                return;
            }
            while (true) {
                (void)parse_string();
                expect_char(':', "after object key");
                skip_value(depth + 1);
                skip_ws();
                if (peek() == ',') {
                    ++pos_;
                    continue;
                }
                expect_char('}', "at end of object");
                return;
            }
        }
        if (ch == '[') {
            ++pos_;
            skip_ws();
            if (peek() == ']') {
                ++pos_;
                return;
            }
            while (true) {
                skip_value(depth + 1);
                skip_ws();
                if (peek() == ',') {
                    ++pos_;
                    continue;
                }
                expect_char(']', "at end of array");
                return;
            }
        }
        if (src_.substr(pos_, 4) == "true") {
            pos_ += 4;
            return;
        }
        if (src_.substr(pos_, 5) == "false") {
            pos_ += 5;
            return;
        }
        if (src_.substr(pos_, 4) == "null") {
            pos_ += 4;
            return;
        }
        if (ch == '-' || std::isdigit(static_cast<unsigned char>(ch))) {
            if (src_[pos_] == '-')
                ++pos_;
            if (pos_ >= src_.size() || !std::isdigit(static_cast<unsigned char>(src_[pos_])))
                throw std::runtime_error("bundle_manifest.json: malformed number");
            while (pos_ < src_.size() && std::isdigit(static_cast<unsigned char>(src_[pos_])))
                ++pos_;
            if (pos_ < src_.size() && src_[pos_] == '.') {
                ++pos_;
                if (pos_ >= src_.size() || !std::isdigit(static_cast<unsigned char>(src_[pos_])))
                    throw std::runtime_error("bundle_manifest.json: malformed fractional number");
                while (pos_ < src_.size() && std::isdigit(static_cast<unsigned char>(src_[pos_])))
                    ++pos_;
            }
            if (pos_ < src_.size() && (src_[pos_] == 'e' || src_[pos_] == 'E')) {
                ++pos_;
                if (pos_ < src_.size() && (src_[pos_] == '+' || src_[pos_] == '-'))
                    ++pos_;
                if (pos_ >= src_.size() || !std::isdigit(static_cast<unsigned char>(src_[pos_])))
                    throw std::runtime_error("bundle_manifest.json: malformed exponent");
                while (pos_ < src_.size() && std::isdigit(static_cast<unsigned char>(src_[pos_])))
                    ++pos_;
            }
            return;
        }
        throw std::runtime_error("bundle_manifest.json: unexpected token");
    }

    std::vector<int> parse_int_array() {
        expect_char('[', "at start of buckets array");
        std::vector<int> out;
        skip_ws();
        if (peek() == ']') {
            ++pos_;
            return out;
        }
        while (true) {
            const uint64_t val = parse_u64();
            if (val == 0 || val > 65536ULL)
                throw std::runtime_error("bundle_manifest.json: invalid bucket capacity");
            out.push_back(int(val));
            skip_ws();
            if (peek() == ',') {
                ++pos_;
                continue;
            }
            expect_char(']', "at end of buckets array");
            return out;
        }
    }

    ManifestFileEntry parse_file_entry(std::string rel_path) {
        if (!is_safe_manifest_rel_path(rel_path))
            throw std::runtime_error("bundle_manifest.json: unsafe file path '" + rel_path + "'");
        expect_char('{', "at start of file entry");
        bool has_bytes = false;
        bool has_sha = false;
        ManifestFileEntry entry{};
        entry.rel_path = std::move(rel_path);
        skip_ws();
        if (peek() != '}') {
            while (true) {
                const std::string field = parse_string();
                expect_char(':', "after file entry key");
                if (field == "bytes") {
                    if (has_bytes)
                        throw std::runtime_error("bundle_manifest.json: duplicate 'bytes' for " + entry.rel_path);
                    entry.bytes = parse_u64();
                    has_bytes = true;
                } else if (field == "sha256") {
                    if (has_sha)
                        throw std::runtime_error("bundle_manifest.json: duplicate 'sha256' for " + entry.rel_path);
                    entry.sha256 = parse_string();
                    has_sha = true;
                } else {
                    skip_value(1);
                }
                skip_ws();
                if (peek() == ',') {
                    ++pos_;
                    continue;
                }
                break;
            }
        }
        expect_char('}', "at end of file entry");
        if (!has_bytes || entry.bytes == 0)
            throw std::runtime_error("bundle_manifest.json: missing or zero 'bytes' for " + entry.rel_path);
        if (!has_sha || !is_valid_sha256_hex(entry.sha256))
            throw std::runtime_error("bundle_manifest.json: invalid 'sha256' for " + entry.rel_path);
        return entry;
    }

    std::vector<ManifestFileEntry> parse_files_object() {
        expect_char('{', "at start of 'files' object");
        std::vector<ManifestFileEntry> out;
        skip_ws();
        if (peek() != '}') {
            while (true) {
                std::string rel_path = parse_string();
                expect_char(':', "after file path key");
                out.push_back(parse_file_entry(std::move(rel_path)));
                skip_ws();
                if (peek() == ',') {
                    ++pos_;
                    continue;
                }
                break;
            }
        }
        expect_char('}', "at end of 'files' object");
        return out;
    }

    BundleManifest parse_root() {
        expect_char('{', "at start of bundle_manifest.json");
        BundleManifest manifest{};
        bool has_schema = false;
        bool has_family = false;
        bool has_precision = false;
        bool has_stages = false;
        bool has_head = false;
        bool has_vocab = false;
        bool has_files = false;

        skip_ws();
        if (peek() != '}') {
            while (true) {
                const std::string key = parse_string();
                expect_char(':', "after top-level key");
                if (key == "schema_version") {
                    if (has_schema)
                        throw std::runtime_error("bundle_manifest.json: duplicate 'schema_version' key");
                    const uint64_t ver = parse_u64();
                    if (ver != 1ULL)
                        throw std::runtime_error("bundle_manifest.json: unsupported schema_version " +
                                                 std::to_string(ver));
                    manifest.schema_version = uint32_t(ver);
                    has_schema = true;
                } else if (key == "model_family") {
                    if (has_family)
                        throw std::runtime_error("bundle_manifest.json: duplicate 'model_family' key");
                    const std::string fam = parse_string();
                    if (fam == "cohere" || fam == "cohere_asr_v2") {
                        manifest.family = ModelFamily::cohere;
                    } else if (fam == "parakeet" || fam == "parakeet_tdt") {
                        manifest.family = ModelFamily::parakeet;
                    } else {
                        throw std::runtime_error("bundle_manifest.json: unknown model_family '" + fam + "'");
                    }
                    has_family = true;
                } else if (key == "model_type") {
                    manifest.model_type = parse_string();
                } else if (key == "precision") {
                    if (has_precision)
                        throw std::runtime_error("bundle_manifest.json: duplicate 'precision' key");
                    const std::string prec = parse_string();
                    const auto parsed_prec = parse_precision(prec);
                    if (!parsed_prec)
                        throw std::runtime_error("bundle_manifest.json: unknown precision '" + prec + "'");
                    manifest.precision = *parsed_prec;
                    has_precision = true;
                } else if (key == "encoder_layout") {
                    manifest.encoder_layout = parse_string();
                } else if (key == "stages") {
                    if (has_stages)
                        throw std::runtime_error("bundle_manifest.json: duplicate 'stages' key");
                    const uint64_t st = parse_u64();
                    if (st == 0 || st > 32ULL)
                        throw std::runtime_error("bundle_manifest.json: stages out of range [1, 32]");
                    manifest.stages = size_t(st);
                    has_stages = true;
                } else if (key == "buckets") {
                    manifest.buckets = parse_int_array();
                } else if (key == "head_file") {
                    if (has_head)
                        throw std::runtime_error("bundle_manifest.json: duplicate 'head_file' key");
                    manifest.head_file = parse_string();
                    has_head = true;
                } else if (key == "vocab_file") {
                    if (has_vocab)
                        throw std::runtime_error("bundle_manifest.json: duplicate 'vocab_file' key");
                    manifest.vocab_file = parse_string();
                    has_vocab = true;
                } else if (key == "files") {
                    if (has_files)
                        throw std::runtime_error("bundle_manifest.json: duplicate 'files' key");
                    manifest.files = parse_files_object();
                    has_files = true;
                } else {
                    skip_value(1);
                }
                skip_ws();
                if (peek() == ',') {
                    ++pos_;
                    continue;
                }
                break;
            }
        }
        expect_char('}', "at end of bundle_manifest.json");
        if (!at_end())
            throw std::runtime_error("bundle_manifest.json: trailing content after root object");
        if (!has_schema)
            throw std::runtime_error("bundle_manifest.json: missing 'schema_version'");
        if (!has_family)
            throw std::runtime_error("bundle_manifest.json: missing 'model_family'");
        if (!has_precision)
            throw std::runtime_error("bundle_manifest.json: missing 'precision'");
        if (!has_files || manifest.files.empty())
            throw std::runtime_error("bundle_manifest.json: missing or empty 'files' table");

        std::sort(manifest.files.begin(), manifest.files.end(),
                  [](const ManifestFileEntry &a, const ManifestFileEntry &b) { return a.rel_path < b.rel_path; });
        for (size_t idx = 1; idx < manifest.files.size(); ++idx) {
            if (manifest.files[idx].rel_path == manifest.files[idx - 1].rel_path) {
                throw std::runtime_error("bundle_manifest.json: duplicate file entry '" +
                                         manifest.files[idx].rel_path + "'");
            }
        }

        const auto has_file = [&](std::string_view rel) {
            const auto it = std::lower_bound(
                manifest.files.begin(), manifest.files.end(), rel,
                [](const ManifestFileEntry &entry, std::string_view target) { return entry.rel_path < target; });
            return it != manifest.files.end() && it->rel_path == rel;
        };

        if (manifest.family == ModelFamily::cohere) {
            if (manifest.head_file.empty() || !has_file(manifest.head_file))
                throw std::runtime_error("bundle_manifest.json: missing Cohere head_file in 'files'");
            if (manifest.vocab_file.empty() || !has_file(manifest.vocab_file))
                throw std::runtime_error("bundle_manifest.json: missing Cohere vocab_file in 'files'");
            if (manifest.stages >= 2) {
                for (size_t s = 0; s < manifest.stages; ++s) {
                    const std::string prefix = "encoder_s" + std::to_string(s) + "_t112.mlmodelc/";
                    if (!has_file(prefix + "model.mil") && !has_file(prefix + "coremldata.bin")) {
                        throw std::runtime_error("bundle_manifest.json: missing staged encoder payload for stage " +
                                                 std::to_string(s));
                    }
                }
            } else {
                const std::string prefix = "encoder_t112.mlmodelc/";
                if (!has_file(prefix + "model.mil") && !has_file(prefix + "coremldata.bin")) {
                    throw std::runtime_error("bundle_manifest.json: missing single-stage encoder_t112.mlmodelc payload");
                }
            }
        } else {
            if (!manifest.head_file.empty() && !has_file(manifest.head_file))
                throw std::runtime_error("bundle_manifest.json: head_file absent from 'files'");
            if (!manifest.vocab_file.empty() && !has_file(manifest.vocab_file))
                throw std::runtime_error("bundle_manifest.json: vocab_file absent from 'files'");
        }

        const bool has_encoder_payload = std::any_of(manifest.files.begin(), manifest.files.end(),
                                                     [](const ManifestFileEntry &entry) {
                                                         return entry.rel_path.find(".mlmodelc/model.mil") !=
                                                                    std::string::npos ||
                                                                entry.rel_path.find(".mlmodelc/coremldata.bin") !=
                                                                    std::string::npos;
                                                     });
        if (!has_encoder_payload)
            throw std::runtime_error("bundle_manifest.json: no compiled .mlmodelc encoder files listed");

        return manifest;
    }
};

} // namespace

bool is_safe_manifest_rel_path(std::string_view rel) noexcept {
    if (rel.empty() || rel == "bundle_manifest.json")
        return false;
    if (rel.front() == '/' || rel.back() == '/')
        return false;
    size_t seg_start = 0;
    for (size_t idx = 0; idx <= rel.size(); ++idx) {
        if (idx < rel.size()) {
            const unsigned char ch = static_cast<unsigned char>(rel[idx]);
            if (ch < 0x20u || ch == 0x7fu || ch == '\\')
                return false;
        }
        if (idx == rel.size() || rel[idx] == '/') {
            const std::string_view seg = rel.substr(seg_start, idx - seg_start);
            if (seg.empty() || seg == "." || seg == "..")
                return false;
            seg_start = idx + 1;
        }
    }
    return true;
}

bool is_valid_sha256_hex(std::string_view hex) noexcept {
    if (hex.size() != 64)
        return false;
    for (const char ch : hex) {
        const bool digit = (ch >= '0' && ch <= '9');
        const bool lower_hex = (ch >= 'a' && ch <= 'f');
        if (!digit && !lower_hex)
            return false;
    }
    return true;
}

BundleManifest parse_bundle_manifest(std::string_view json_text) {
    ManifestJsonParser parser(json_text);
    return parser.parse_root();
}

const char *model_family_name(ModelFamily family) noexcept {
    switch (family) {
    case ModelFamily::parakeet:
        return "parakeet";
    case ModelFamily::cohere:
        return "cohere";
    }
    return "parakeet";
}

const char *encoder_layout_name(EncoderLayout layout) noexcept {
    switch (layout) {
    case EncoderLayout::single_bucket:
        return "single_bucket";
    case EncoderLayout::dual_bucket:
        return "dual_bucket";
    case EncoderLayout::shared_enumerated:
        return "shared_enumerated";
    case EncoderLayout::staged_chain:
        return "staged_chain";
    }
    return "single_bucket";
}

std::optional<BundleInfo> inspect_coreml_bundle(const std::string &directory, std::optional<Precision> precision,
                                                bool allow_nested_children) {
    if (directory.empty())
        return std::nullopt;
    const fs::path root(directory);
    std::vector<std::pair<fs::path, fs::path>> candidates;
    if (precision.has_value()) {
        candidates.emplace_back(root / (std::string("coreml_") + prec_tag(*precision)), root);
    }
    candidates.emplace_back(root, root);

    if (allow_nested_children) {
        std::error_code ec;
        std::vector<fs::path> children;
        if (fs::is_directory(root, ec)) {
            for (const auto &entry : fs::directory_iterator(root, ec)) {
                if (!entry.is_directory(ec))
                    continue;
                const std::string name = entry.path().filename().string();
                if (name.rfind("coreml_", 0) == 0 || name.rfind(".", 0) == 0)
                    continue;
                children.push_back(entry.path());
            }
        }
        std::sort(children.begin(), children.end());
        for (const auto &child : children) {
            if (precision.has_value())
                candidates.emplace_back(child / (std::string("coreml_") + prec_tag(*precision)), child);
            candidates.emplace_back(child, child);
        }
    }

    for (const auto &[cand, parent_root] : candidates) {
        if (auto info = inspect_single_dir(cand, parent_root))
            return info;
    }
    return std::nullopt;
}

bool has_valid_coreml_bundle(const std::string &root_dir, Precision precision) {
    if (root_dir.empty())
        return false;
    const fs::path root(root_dir);
    const fs::path sub = root / (std::string("coreml_") + prec_tag(precision));
    return inspect_single_dir(sub, root).has_value();
}

std::vector<std::string> stale_ios_bundle_entries(const std::string &bundle_dir) {
    std::error_code ec;
    const fs::path dir(bundle_dir);
    if (!fs::is_directory(dir, ec))
        return {};

    const fs::path parent = dir.parent_path();
    const auto info = inspect_single_dir(dir, parent.empty() ? dir : parent);
    if (!info.has_value())
        return {}; // never delete entries from an incomplete or invalid bundle

    std::vector<std::string> candidates;
    if (info->family == ModelFamily::cohere) {
        candidates.push_back("encoder.mlmodelc");
        candidates.push_back("encoder_t32.mlmodelc");
        candidates.push_back("tokenizer.vocab");
        if (info->layout == EncoderLayout::staged_chain) {
            candidates.push_back("encoder_t112.mlmodelc");
            for (size_t s = 0; s < 32; ++s) {
                candidates.push_back("encoder_s" + std::to_string(s) + "_t32.mlmodelc");
                if (s >= info->stage_count)
                    candidates.push_back("encoder_s" + std::to_string(s) + "_t112.mlmodelc");
            }
        } else {
            for (size_t s = 0; s < 32; ++s) {
                candidates.push_back("encoder_s" + std::to_string(s) + "_t32.mlmodelc");
                candidates.push_back("encoder_s" + std::to_string(s) + "_t112.mlmodelc");
            }
        }
    } else if (info->has_shared_encoder) {
        candidates = {"encoder_t32.mlmodelc", "encoder_t112.mlmodelc"};
    } else if (info->has_t112_bucket) {
        candidates = {"encoder_t32.mlmodelc"};
    }

    std::vector<std::string> existing;
    for (const auto &name : candidates) {
        if (fs::exists(dir / name, ec))
            existing.push_back(name);
    }
    return existing;
}

} // namespace dictate
