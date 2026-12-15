// Checks what `ane-dictate download` takes for a whole file, SHA-256 verification, backup exclusion, and pinned URLs.
#include "ane/safetensors.hpp"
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
    {
        const std::string min_hdr = R"({"a":{"dtype":"F32","shape":[2],"data_offsets":[0,8]}})";
        std::string exact_max = min_hdr;
        exact_max.append(ane_io::max_safetensors_header_bytes - min_hdr.size(), ' ');
        write_file(path, safetensors(exact_max, 8));
        check(safetensors_complete(path), "header at max_safetensors_header_bytes (16 MiB) is accepted");
        exact_max.push_back(' ');
        write_file(path, safetensors(exact_max, 8));
        check(!safetensors_complete(path), "header at max_safetensors_header_bytes + 1 (>16 MiB) is rejected");
        std::filesystem::remove(path);
    }

    // FIPS 180-4 SHA-256 test vectors ("", "abc", multi-block >64B).
    const auto sha_empty = (dir / "empty.bin").string();
    write_file(sha_empty, "");
    check(sha256_file(sha_empty) == "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855",
          "SHA-256 of empty file");
    const auto sha_abc = (dir / "abc.bin").string();
    write_file(sha_abc, "abc");
    check(sha256_file(sha_abc) == "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad",
          "SHA-256 of 'abc'");
    const auto sha_multi = (dir / "multi.bin").string();
    write_file(sha_multi, "abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq");
    check(sha256_file(sha_multi) == "248d6a61d20638b8e5c026930c3e6039a33ce45964ff2167f6ecedd419db06c1",
          "SHA-256 of 448-bit multi-block vector");

    check(exclude_from_backup(sha_abc), "sets NSURLIsExcludedFromBackupKey on downloaded file");

    const auto mil_path = (dir / "test.mil").string();
    write_file(mil_path, "program(1.3) { func main<ios18>() {} }\n");
    check(mil_complete(mil_path), "valid MIL 1.3 program passes mil_complete");
    write_file(mil_path, "<!DOCTYPE html>error");
    check(!mil_complete(mil_path), "HTML error response fails mil_complete");

    // --- Cohere Transcribe 2.0 HF URLs, revision pinning & manifest verification ---
    check(cohere_bundle_remote_subdir(CohereBundleVariant::full_2b, Precision::q8) == "coreml_q8",
          "Cohere 2B q8 remote subdir");
    check(cohere_bundle_remote_subdir(CohereBundleVariant::full_2b, Precision::q4) == "coreml_q4",
          "Cohere 2B q4 remote subdir");
    check(cohere_bundle_remote_subdir(CohereBundleVariant::nano, Precision::q4) == "nano/coreml_q4",
          "Cohere Nano q4 remote subdir");
    {
        bool nano_q8_threw = false;
        try {
            (void)cohere_bundle_remote_subdir(CohereBundleVariant::nano, Precision::q8);
        } catch (const std::invalid_argument &) {
            nano_q8_threw = true;
        }
        check(nano_q8_threw, "Cohere Nano q8 fails loudly as unsupported");
    }
    check(cohere_base_url(CohereBundleVariant::full_2b, Precision::q8, "0123456789abcdef0123456789abcdef01234567") ==
              "https://huggingface.co/avion23/cohere-transcribe-2.0-ane/resolve/"
              "0123456789abcdef0123456789abcdef01234567/coreml_q8/",
          "cohere_base_url pins explicit commit SHA");
    check(cohere_base_url(CohereBundleVariant::nano, Precision::q4) ==
              std::string("https://huggingface.co/") + cohere_ane_repo + "/resolve/" + cohere_ane_revision +
              "/nano/coreml_q4/",
          "cohere_base_url defaults to named cohere_ane_revision constant");
    {
        bool bad_rev_threw = false;
        try {
            (void)cohere_base_url(CohereBundleVariant::full_2b, Precision::q8, "../evil");
        } catch (const std::invalid_argument &) {
            bad_rev_threw = true;
        }
        check(bad_rev_threw, "cohere_base_url rejects unsafe revision string");
    }

    // Build a real synthetic 3-stage Cohere Q8 bundle on disk and verify manifest parsing + cryptographic checks.
    const auto cohere_dir = dir / "cohere_q8_bundle";
    const std::string cohere_vocab_json = R"({"model_type":"cohere_asr_v2","pieces":["\u2581","<|endoftext|>"]})";
    const std::string valid_head = safetensors(header, 20);
    const std::string valid_mil = "program(1.3) { func main<ios18>() {} }\n";
    const std::string valid_weights = "cohere_stage_weights_payload_0123456789";

    const auto write_cohere_stage = [&](const std::filesystem::path &root, int stage) {
        const auto sdir = root / ("encoder_s" + std::to_string(stage) + "_t112.mlmodelc");
        std::filesystem::create_directories(sdir / "weights");
        write_file(sdir / "model.mil", valid_mil);
        write_file(sdir / "coremldata.bin", "coreml");
        write_file(sdir / "weights" / "weight.bin", valid_weights + std::to_string(stage));
    };
    std::filesystem::create_directories(cohere_dir);
    write_file(cohere_dir / "cpu_head.safetensors", valid_head);
    write_file(cohere_dir / "cohere_vocab.json", cohere_vocab_json);
    write_cohere_stage(cohere_dir, 0);
    write_cohere_stage(cohere_dir, 1);
    write_cohere_stage(cohere_dir, 2);

    check(cohere_vocab_complete((cohere_dir / "cohere_vocab.json").string()),
          "valid cohere_vocab.json passes cohere_vocab_complete");

    auto file_entry_json = [&](const std::string &rel) {
        const auto p = cohere_dir / rel;
        return "\"" + rel + "\": {\"bytes\": " + std::to_string(std::filesystem::file_size(p)) + ", \"sha256\": \"" +
               sha256_file(p.string()) + "\"}";
    };
    const std::string valid_manifest_json =
        "{\n"
        "  \"schema_version\": 1,\n"
        "  \"model_family\": \"cohere\",\n"
        "  \"model_type\": \"cohere_asr_v2\",\n"
        "  \"precision\": \"q8\",\n"
        "  \"encoder_layout\": \"staged_chain\",\n"
        "  \"stages\": 3,\n"
        "  \"buckets\": [112],\n"
        "  \"head_file\": \"cpu_head.safetensors\",\n"
        "  \"vocab_file\": \"cohere_vocab.json\",\n"
        "  \"files\": {\n"
        "    " +
        file_entry_json("cohere_vocab.json") + ",\n    " + file_entry_json("cpu_head.safetensors") + ",\n    " +
        file_entry_json("encoder_s0_t112.mlmodelc/coremldata.bin") + ",\n    " +
        file_entry_json("encoder_s0_t112.mlmodelc/model.mil") + ",\n    " +
        file_entry_json("encoder_s0_t112.mlmodelc/weights/weight.bin") + ",\n    " +
        file_entry_json("encoder_s1_t112.mlmodelc/coremldata.bin") + ",\n    " +
        file_entry_json("encoder_s1_t112.mlmodelc/model.mil") + ",\n    " +
        file_entry_json("encoder_s1_t112.mlmodelc/weights/weight.bin") + ",\n    " +
        file_entry_json("encoder_s2_t112.mlmodelc/coremldata.bin") + ",\n    " +
        file_entry_json("encoder_s2_t112.mlmodelc/model.mil") + ",\n    " +
        file_entry_json("encoder_s2_t112.mlmodelc/weights/weight.bin") +
        "\n  }\n}\n";
    write_file(cohere_dir / "bundle_manifest.json", valid_manifest_json);

    const BundleManifest parsed = parse_bundle_manifest(valid_manifest_json);
    check(parsed.schema_version == 1 && parsed.family == ModelFamily::cohere && parsed.precision == Precision::q8 &&
              parsed.stages == 3 && parsed.files.size() == 11,
          "parse_bundle_manifest parses valid 3-stage Cohere Q8 manifest");
    check(cohere_bundle_complete(cohere_dir.string(), Precision::q8),
          "cohere_bundle_complete accepts valid manifest-backed Q8 bundle");
    check(!cohere_bundle_complete(cohere_dir.string(), Precision::q4),
          "cohere_bundle_complete rejects precision mismatch (q4 vs q8)");
    {
        bool ok = true;
        try {
            verify_bundle_against_manifest(cohere_dir.string(), parsed, Precision::q8);
        } catch (const std::exception &) {
            ok = false;
        }
        check(ok, "verify_bundle_against_manifest passes on intact 3-stage Cohere bundle");
    }

    const auto expect_parse_reject = [&](const std::string &json, const char *label) {
        bool threw = false;
        try {
            (void)parse_bundle_manifest(json);
        } catch (const std::runtime_error &) {
            threw = true;
        }
        check(threw, label);
    };

    // Path traversal, unsafe characters, bad digests, missing required files.
    const std::string dummy_sha(64, 'a');
    expect_parse_reject(
        R"({"schema_version":1,"model_family":"cohere","precision":"q4","stages":1,"head_file":"cpu_head.safetensors",)"
        R"("vocab_file":"cohere_vocab.json","files":{"../escape.bin":{"bytes":4,"sha256":")" +
            dummy_sha + R"("},"cpu_head.safetensors":{"bytes":4,"sha256":")" + dummy_sha +
            R"("},"cohere_vocab.json":{"bytes":4,"sha256":")" + dummy_sha +
            R"("},"encoder_t112.mlmodelc/model.mil":{"bytes":4,"sha256":")" + dummy_sha + R"("}}})",
        "parse_bundle_manifest rejects '../' path traversal");
    expect_parse_reject(
        R"({"schema_version":1,"model_family":"cohere","precision":"q4","stages":1,"head_file":"cpu_head.safetensors",)"
        R"("vocab_file":"cohere_vocab.json","files":{"\u002e\u002e/escape.bin":{"bytes":4,"sha256":")" +
            dummy_sha + R"("},"cpu_head.safetensors":{"bytes":4,"sha256":")" + dummy_sha +
            R"("},"cohere_vocab.json":{"bytes":4,"sha256":")" + dummy_sha +
            R"("},"encoder_t112.mlmodelc/model.mil":{"bytes":4,"sha256":")" + dummy_sha + R"("}}})",
        "parse_bundle_manifest rejects JSON-escaped \\u002e\\u002e path traversal");
    expect_parse_reject(
        R"({"schema_version":1,"model_family":"cohere","precision":"q4","stages":1,"head_file":"cpu_head.safetensors",)"
        R"("vocab_file":"cohere_vocab.json","files":{"/abs/path.bin":{"bytes":4,"sha256":")" +
            dummy_sha + R"("},"cpu_head.safetensors":{"bytes":4,"sha256":")" + dummy_sha +
            R"("},"cohere_vocab.json":{"bytes":4,"sha256":")" + dummy_sha +
            R"("},"encoder_t112.mlmodelc/model.mil":{"bytes":4,"sha256":")" + dummy_sha + R"("}}})",
        "parse_bundle_manifest rejects absolute paths");
    expect_parse_reject(
        R"({"schema_version":1,"model_family":"cohere","precision":"q4","stages":1,"head_file":"cpu_head.safetensors",)"
        R"("vocab_file":"cohere_vocab.json","files":{"bundle_manifest.json":{"bytes":4,"sha256":")" +
            dummy_sha + R"("},"cpu_head.safetensors":{"bytes":4,"sha256":")" + dummy_sha +
            R"("},"cohere_vocab.json":{"bytes":4,"sha256":")" + dummy_sha +
            R"("},"encoder_t112.mlmodelc/model.mil":{"bytes":4,"sha256":")" + dummy_sha + R"("}}})",
        "parse_bundle_manifest rejects self-referential bundle_manifest.json entry");
    expect_parse_reject(
        R"({"schema_version":1,"model_family":"cohere","precision":"q4","stages":1,"head_file":"cpu_head.safetensors",)"
        R"("vocab_file":"cohere_vocab.json","files":{"cpu_head.safetensors":{"bytes":4,"sha256":")" +
            std::string(64, 'A') + R"("},"cohere_vocab.json":{"bytes":4,"sha256":")" + dummy_sha +
            R"("},"encoder_t112.mlmodelc/model.mil":{"bytes":4,"sha256":")" + dummy_sha + R"("}}})",
        "parse_bundle_manifest rejects uppercase SHA-256 hex");
    expect_parse_reject(
        R"({"schema_version":1,"model_family":"cohere","precision":"q4","stages":1,"head_file":"cpu_head.safetensors",)"
        R"("vocab_file":"cohere_vocab.json","files":{"cpu_head.safetensors":{"bytes":4,"sha256":")" +
            dummy_sha + R"("},"encoder_t112.mlmodelc/model.mil":{"bytes":4,"sha256":")" + dummy_sha + R"("}}})",
        "parse_bundle_manifest rejects missing vocab_file in files");
    expect_parse_reject(
        R"({"schema_version":1,"model_family":"cohere","precision":"q4","stages":1,"head_file":"cpu_head.safetensors",)"
        R"("vocab_file":"cohere_vocab.json","files":{"cpu_head.safetensors":{"bytes":4,"sha256":")" +
            dummy_sha + R"("},"cohere_vocab.json":{"bytes":4,"sha256":")" + dummy_sha +
            R"("},"encoder_t32.mlmodelc/model.mil":{"bytes":4,"sha256":")" + dummy_sha + R"("}}})",
        "parse_bundle_manifest rejects single-stage Cohere manifest missing encoder_t112.mlmodelc");
    expect_parse_reject(
        R"({"schema_version":1,"model_family":"cohere","precision":"q8","stages":3,"head_file":"cpu_head.safetensors",)"
        R"("vocab_file":"cohere_vocab.json","files":{"cpu_head.safetensors":{"bytes":4,"sha256":")" +
            dummy_sha + R"("},"cohere_vocab.json":{"bytes":4,"sha256":")" + dummy_sha +
            R"("},"encoder_s0_t112.mlmodelc/model.mil":{"bytes":4,"sha256":")" + dummy_sha +
            R"("},"encoder_s1_t112.mlmodelc/model.mil":{"bytes":4,"sha256":")" + dummy_sha + R"("}}})",
        "parse_bundle_manifest rejects staged Cohere manifest missing stage 2");

    // RFC 8259 UTF-16 surrogate pairs decode to 4-byte UTF-8; lone or malformed surrogates fail closed.
    {
        const std::string ok_surrogate =
            R"({"schema_version":1,"model_family":"cohere","model_type":"cohere_\uD83D\uDE80","precision":"q4","stages":1,)"
            R"("head_file":"cpu_head.safetensors","vocab_file":"cohere_vocab.json","files":{"cpu_head.safetensors":{"bytes":4,"sha256":")" +
            dummy_sha + R"("},"cohere_vocab.json":{"bytes":4,"sha256":")" + dummy_sha +
            R"("},"encoder_t112.mlmodelc/model.mil":{"bytes":4,"sha256":")" + dummy_sha + R"("}}})";
        const BundleManifest m_surr = parse_bundle_manifest(ok_surrogate);
        check(m_surr.model_type == "cohere_\xF0\x9F\x9A\x80",
              "parse_bundle_manifest decodes valid UTF-16 surrogate pair to 4-byte UTF-8");
    }
    expect_parse_reject(
        R"({"schema_version":1,"model_family":"cohere","model_type":"\uD83D","precision":"q4","stages":1,)"
        R"("head_file":"cpu_head.safetensors","vocab_file":"cohere_vocab.json","files":{"cpu_head.safetensors":{"bytes":4,"sha256":")" +
            dummy_sha + R"("},"cohere_vocab.json":{"bytes":4,"sha256":")" + dummy_sha +
            R"("},"encoder_t112.mlmodelc/model.mil":{"bytes":4,"sha256":")" + dummy_sha + R"("}}})",
        "parse_bundle_manifest rejects unpaired high UTF-16 surrogate");
    expect_parse_reject(
        R"({"schema_version":1,"model_family":"cohere","model_type":"\uD83D\u0041","precision":"q4","stages":1,)"
        R"("head_file":"cpu_head.safetensors","vocab_file":"cohere_vocab.json","files":{"cpu_head.safetensors":{"bytes":4,"sha256":")" +
            dummy_sha + R"("},"cohere_vocab.json":{"bytes":4,"sha256":")" + dummy_sha +
            R"("},"encoder_t112.mlmodelc/model.mil":{"bytes":4,"sha256":")" + dummy_sha + R"("}}})",
        "parse_bundle_manifest rejects high UTF-16 surrogate followed by non-low escape");
    expect_parse_reject(
        R"({"schema_version":1,"model_family":"cohere","model_type":"\uDC00","precision":"q4","stages":1,)"
        R"("head_file":"cpu_head.safetensors","vocab_file":"cohere_vocab.json","files":{"cpu_head.safetensors":{"bytes":4,"sha256":")" +
            dummy_sha + R"("},"cohere_vocab.json":{"bytes":4,"sha256":")" + dummy_sha +
            R"("},"encoder_t112.mlmodelc/model.mil":{"bytes":4,"sha256":")" + dummy_sha + R"("}}})",
        "parse_bundle_manifest rejects lone low UTF-16 surrogate");

    // Checksum mismatch (exact same byte length, 1 byte flipped).
    {
        const auto wpath = cohere_dir / "encoder_s1_t112.mlmodelc" / "weights" / "weight.bin";
        std::string corrupted = valid_weights + "1";
        corrupted[0] = 'X';
        write_file(wpath, corrupted);
        bool sha_rejected = false;
        try {
            verify_bundle_against_manifest(cohere_dir.string(), parsed, Precision::q8);
        } catch (const std::runtime_error &e) {
            sha_rejected = std::string(e.what()).find("SHA-256 mismatch") != std::string::npos;
        }
        check(sha_rejected, "verify_bundle_against_manifest rejects 1-byte checksum mismatch");
        write_file(wpath, valid_weights + "1");
    }

    // Size mismatch (truncated by 1 byte).
    {
        const auto wpath = cohere_dir / "encoder_s2_t112.mlmodelc" / "weights" / "weight.bin";
        write_file(wpath, valid_weights);
        bool size_rejected = false;
        try {
            verify_bundle_against_manifest(cohere_dir.string(), parsed, Precision::q8);
        } catch (const std::runtime_error &e) {
            size_rejected = std::string(e.what()).find("size mismatch") != std::string::npos;
        }
        check(size_rejected, "verify_bundle_against_manifest rejects byte-size mismatch");
        write_file(wpath, valid_weights + "2");
    }

    // Missing required file.
    {
        const auto mpath = cohere_dir / "encoder_s0_t112.mlmodelc" / "model.mil";
        std::filesystem::remove(mpath);
        bool missing_rejected = false;
        try {
            verify_bundle_against_manifest(cohere_dir.string(), parsed, Precision::q8);
        } catch (const std::runtime_error &e) {
            missing_rejected = std::string(e.what()).find("missing required file") != std::string::npos;
        }
        check(missing_rejected, "verify_bundle_against_manifest rejects missing file");
        write_file(mpath, valid_mil);
    }

    // Symlink smuggling inside bundle directory must be rejected.
    {
        const auto outside = dir / "outside_weight.bin";
        write_file(outside, valid_weights + "0");
        const auto wpath = cohere_dir / "encoder_s0_t112.mlmodelc" / "weights" / "weight.bin";
        std::filesystem::remove(wpath);
        std::filesystem::create_symlink(outside, wpath);
        bool symlink_rejected = false;
        try {
            verify_bundle_against_manifest(cohere_dir.string(), parsed, Precision::q8);
        } catch (const std::runtime_error &e) {
            symlink_rejected = std::string(e.what()).find("symlink") != std::string::npos;
        }
        check(symlink_rejected, "verify_bundle_against_manifest rejects symlinked file inside bundle");
        std::filesystem::remove(wpath);
        write_file(wpath, valid_weights + "0");
    }

    // Exact manifest_stages enforcement in inspect_coreml_bundle().
    {
        const auto stages_root = dir / "manifest_stages_checks";
        const auto make_cohere_bundle = [&](const std::string &name, int manifest_stages, int num_chain_stages,
                                            bool with_single_112) {
            const auto bdir = stages_root / name;
            std::filesystem::create_directories(bdir);
            write_file(bdir / "cpu_head.safetensors", valid_head);
            write_file(bdir / "cohere_vocab.json", cohere_vocab_json);
            write_file(bdir / "bundle_manifest.json",
                       std::string("{\"model_family\":\"cohere\",\"stages\":") + std::to_string(manifest_stages) +
                           "}\n");
            for (int s = 0; s < num_chain_stages; ++s)
                write_cohere_stage(bdir, s);
            if (with_single_112) {
                const auto single = bdir / "encoder_t112.mlmodelc";
                std::filesystem::create_directories(single / "weights");
                write_file(single / "model.mil", valid_mil);
                write_file(single / "coremldata.bin", "coreml");
                write_file(single / "weights" / "weight.bin", valid_weights);
            }
            return bdir;
        };

        // 1. manifest says stages=1, disk has only s0+s1 (no encoder_t112.mlmodelc) -> must reject.
        const auto b_s1_only_chain = make_cohere_bundle("s1_only_chain", 1, 2, false);
        check(!inspect_coreml_bundle(b_s1_only_chain.string()).has_value(),
              "inspect_coreml_bundle rejects manifest stages=1 when only staged_chain exists");

        // 2. manifest says stages=1, disk has encoder_t112.mlmodelc + leftover s0+s1 -> must resolve as single_bucket (stage_count=1).
        const auto b_s1_with_leftover = make_cohere_bundle("s1_with_leftover", 1, 2, true);
        const auto info_s1 = inspect_coreml_bundle(b_s1_with_leftover.string());
        check(info_s1.has_value() && info_s1->layout == EncoderLayout::single_bucket && info_s1->stage_count == 1,
              "inspect_coreml_bundle honors manifest stages=1 as single_bucket even with leftover staged dirs");

        // 3. manifest says stages=0 -> must always reject (whether single or staged exists).
        const auto b_s0_chain = make_cohere_bundle("s0_chain", 0, 2, false);
        check(!inspect_coreml_bundle(b_s0_chain.string()).has_value(),
              "inspect_coreml_bundle rejects manifest stages=0 with staged_chain");
        const auto b_s0_single = make_cohere_bundle("s0_single", 0, 0, true);
        check(!inspect_coreml_bundle(b_s0_single.string()).has_value(),
              "inspect_coreml_bundle rejects manifest stages=0 with single_bucket");

        // 4. manifest says stages=3, disk has 2 stages -> must reject.
        const auto b_s3_have2 = make_cohere_bundle("s3_have2", 3, 2, false);
        check(!inspect_coreml_bundle(b_s3_have2.string()).has_value(),
              "inspect_coreml_bundle rejects manifest stages=3 when only 2 stages exist");

        // 5. manifest says stages=2, disk has 3 stages -> must reject.
        const auto b_s2_have3 = make_cohere_bundle("s2_have3", 2, 3, false);
        check(!inspect_coreml_bundle(b_s2_have3.string()).has_value(),
              "inspect_coreml_bundle rejects manifest stages=2 when 3 stages exist");

        // 6. manifest says stages=3, disk has exact 3 stages -> must accept.
        const auto b_s3_exact = make_cohere_bundle("s3_exact", 3, 3, false);
        const auto info_s3 = inspect_coreml_bundle(b_s3_exact.string());
        check(info_s3.has_value() && info_s3->layout == EncoderLayout::staged_chain && info_s3->stage_count == 3,
              "inspect_coreml_bundle accepts exact 3-stage manifest match");

        // 7. Unsupported legacy model_family manifest -> must reject cleanly.
        const auto legacy_dir = stages_root / "legacy_family";
        std::filesystem::create_directories(legacy_dir / "encoder_t112.mlmodelc" / "weights");
        write_file(legacy_dir / "cpu_head.safetensors", valid_head);
        write_file(legacy_dir / "cohere_vocab.json", cohere_vocab_json);
        write_file(legacy_dir / "encoder_t112.mlmodelc" / "model.mil", valid_mil);
        write_file(legacy_dir / "encoder_t112.mlmodelc" / "weights" / "weight.bin", valid_weights);
        write_file(legacy_dir / "bundle_manifest.json", "{\"model_family\":\"parakeet\",\"stages\":1}\n");
        check(!inspect_coreml_bundle(legacy_dir.string()).has_value(),
              "inspect_coreml_bundle rejects unsupported legacy model_family");
        expect_parse_reject(
            R"({"schema_version":1,"model_family":"parakeet","precision":"q4","stages":1,"head_file":"cpu_head.safetensors",)"
            R"("vocab_file":"tokenizer.vocab","files":{"cpu_head.safetensors":{"bytes":4,"sha256":")" +
                dummy_sha + R"("},"tokenizer.vocab":{"bytes":4,"sha256":")" + dummy_sha +
                R"("},"encoder_t112.mlmodelc/model.mil":{"bytes":4,"sha256":")" + dummy_sha + R"("}}})",
            "parse_bundle_manifest rejects unsupported legacy model_family");
    }

    // Atomic stage promotion replaces existing final_dir cleanly without leaving .replacing_* behind.
    {
        const auto stage = dir / ".downloading_coreml_q8";
        const auto target = dir / "coreml_q8_promoted";
        std::filesystem::create_directories(target);
        write_file(target / "marker.txt", "old");
        std::filesystem::create_directories(stage);
        write_file(stage / "marker.txt", "new");
        promote_staged_bundle_dir(stage.string(), target.string());
        std::ifstream f(target / "marker.txt");
        std::string content((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
        check(content == "new" && !std::filesystem::exists(stage) &&
                  !std::filesystem::exists(dir / ".replacing_coreml_q8_promoted"),
              "promote_staged_bundle_dir atomically replaces final dir and cleans backup");
    }

    std::filesystem::remove_all(dir);
    if (failures)
        return EXIT_FAILURE;
    std::puts("download-test: all passed");
    return EXIT_SUCCESS;
}
