// Checks what `ane-dictate download` takes for a whole file, SHA-256 verification, backup exclusion, and pinned URLs.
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

    // Immutable Hugging Face revision pinning & backup exclusion.
    const std::string tuned_url = parakeet_base_url(false);
    const std::string stock_url = parakeet_base_url(true);
    check(tuned_url.find("/resolve/main/") == std::string::npos &&
              tuned_url.find(parakeet_tuned_revision) != std::string::npos,
          "tuned URL pins immutable commit revision");
    check(stock_url.find("/resolve/main/") == std::string::npos &&
              stock_url.find(parakeet_stock_revision) != std::string::npos,
          "stock URL pins immutable commit revision");
    check(exclude_from_backup(sha_abc), "sets NSURLIsExcludedFromBackupKey on downloaded file");

    // Pinned CoreML Q4 / Q8 bundle manifests & structural completeness checks.
    const auto &q4_assets = coreml_bundle_assets(Precision::q4);
    const auto &q8_assets = coreml_bundle_assets(Precision::q8);
    check(q4_assets.size() == 13 && q8_assets.size() == 13, "CoreML Q4 and Q8 manifests each pin 13 files");
    check(q4_assets[0].expected_bytes == 43606316ULL, "CoreML Q4 pins F16 BOS-shield cpu_head.safetensors (43.6 MB)");
    for (const auto &asset : q4_assets) {
        check(asset.expected_bytes > 0 && std::string(asset.expected_sha256).size() == 64,
              "every CoreML Q4 asset has non-zero byte length and 64-hex SHA-256");
    }
    const auto mil_path = (dir / "test.mil").string();
    write_file(mil_path, "program(1.3) { func main<ios18>() {} }\n");
    check(mil_complete(mil_path), "valid MIL 1.3 program passes mil_complete");
    write_file(mil_path, "<!DOCTYPE html>error");
    check(!mil_complete(mil_path), "HTML error response fails mil_complete");

    const auto mock_bundle = dir / "coreml_q4";
    check(!coreml_bundle_complete(mock_bundle.string(), Precision::q4), "missing CoreML bundle is not complete");
    std::filesystem::create_directories(mock_bundle / "encoder.mlmodelc" / "weights");
    write_file(mock_bundle / "cpu_head.safetensors", safetensors(header, 20));
    write_file(mock_bundle / "tokenizer.vocab", "<unk>\t0\n\xe2\x96\x81the\t-3.2\n");
    write_file(mock_bundle / "encoder.mlmodelc" / "model.mil", "program(1.3) { func main<ios18>() {} }\n");
    write_file(mock_bundle / "encoder.mlmodelc" / "weights" / "weight.bin", "weights");
    check(coreml_bundle_complete(mock_bundle.string(), Precision::q4),
          "shared encoder.mlmodelc bundle passes structural completeness");
    write_file(mock_bundle / "encoder.mlmodelc" / "weights" / "weight.bin", "");
    check(!coreml_bundle_complete(mock_bundle.string(), Precision::q4),
          "empty weight.bin fails structural completeness");

    std::filesystem::remove_all(dir);
    if (failures)
        return EXIT_FAILURE;
    std::puts("download-test: all passed");
    return EXIT_SUCCESS;
}
