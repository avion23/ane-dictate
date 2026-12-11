#include "asr/bundle_manifest.hpp"

#include <algorithm>
#include <cctype>
#include <filesystem>
#include <fstream>
#include <iterator>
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
        if (cohere_vocab.empty() || scan_112.has_gap_or_orphan)
            return std::nullopt;
        info.vocab_path = cohere_vocab.string();
        if (manifest_stages.has_value() && *manifest_stages >= 2) {
            if (scan_112.contiguous != *manifest_stages)
                return std::nullopt;
        }
        if (scan_112.contiguous >= 2) {
            info.layout = EncoderLayout::staged_chain;
            info.stage_count = scan_112.contiguous;
            info.has_t112_bucket = true;
            info.has_t32_bucket = (!scan_32.has_gap_or_orphan && scan_32.contiguous == scan_112.contiguous);
            return info;
        }
        if (scan_112.contiguous == 1)
            return std::nullopt; // partial multi-stage bundle (s0 alone without s1)
        if (manifest_stages.has_value() && *manifest_stages != 1)
            return std::nullopt;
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

} // namespace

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
