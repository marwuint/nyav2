// Tensor files: what one side writes the other reads back, in memory and through a file; a file
// written by tools/nn_export.py reads in C++; damaged files are rejected with a message.

#include "Nn/byte_io.hpp"
#include "Nn/tensor_file.hpp"
#include "check.hpp"

#include <array>
#include <cstdint>
#include <cstdio>
#include <expected>
#include <print>
#include <string>
#include <string_view>
#include <vector>

namespace {

using namespace nyav2;

// True when `result` is an error whose message contains `fragment`.
template<typename T>
bool failed_with(std::expected<T, std::string> const& result, std::string_view fragment) {
    return !result.has_value() && result.error().contains(fragment);
}

// #embed fills an array of deduced size; std::to_array of a large file exceeds GCC's constexpr
// loop limit.
// NOLINTNEXTLINE(modernize-avoid-c-arrays)
constexpr uint8_t python_file[] = {
#embed "vectors/random_models.svnt"
};

PictureTensors sample_record(uint64_t picture) {
    PictureTensors r{.picture = picture, .tensors = {}};
    r.tensors.push_back({
        .name = "split_probability",
        .shape = {2, 3},
        .data = std::vector<uint8_t>{0, 1, 2, 253, 254, 255},
    });
    r.tensors.push_back({.name = "i8", .shape = {2}, .data = std::vector<int8_t>{-128, 127}});
    r.tensors.push_back(
        {.name = "top_modes", .shape = {1, 1, 1, 2}, .data = std::vector<int16_t>{-32768, 32767}}
    );
    r.tensors.push_back(
        {.name = "motion", .shape = {3}, .data = std::vector<int32_t>{INT32_MIN, 0, INT32_MAX}}
    );
    r.tensors.push_back(
        {.name = "qp offset", .shape = {2}, .data = std::vector<float>{-1.5F, 1e-30F}}
    );
    r.tensors.push_back({.name = "samples", .shape = {1}, .data = std::vector<uint16_t>{65535}});
    return r;
}

bool same(PictureTensors const& a, PictureTensors const& b) {
    if (a.picture != b.picture || a.tensors.size() != b.tensors.size()) {
        return false;
    }
    for (size_t i = 0; i < a.tensors.size(); ++i) {
        Tensor const& x = a.tensors[i];
        Tensor const& y = b.tensors[i];
        if (x.name != y.name || x.shape != y.shape || x.data != y.data) {
            return false;
        }
    }
    return true;
}

std::vector<uint8_t> sample_file() {
    std::vector<uint8_t> bytes = encode_tensor_file_header("test");
    encode_tensor_record(bytes, sample_record(7));
    encode_tensor_record(bytes, PictureTensors{.picture = 8, .tensors = {}});
    return bytes;
}

void expect_rejected(std::vector<uint8_t> const& bytes, std::string const& fragment) {
    std::expected<TensorFile, std::string> const file = parse_tensor_file(bytes);
    if (file) {
        std::println(stderr, "accepted a tensor file that should fail with '{}'", fragment);
        CHECK(false);
    } else if (!file.error().contains(fragment)) {
        std::println(stderr, "message '{}' does not contain '{}'", file.error(), fragment);
        CHECK(false);
    }
}

// Rewrites the checksum of the record that starts at `at` after an edit inside it.
void reseal_record(std::vector<uint8_t>& bytes, size_t at) {
    ByteReader reader(std::span<uint8_t const>(bytes).subspan(at, 4));
    auto const size = reader.read<uint32_t>();
    uint32_t const sum = fnv1a(std::span<uint8_t const>(bytes).subspan(at + 4, size - 4));
    for (size_t i = 0; i < 4; ++i) {
        bytes[at + size + i] = static_cast<uint8_t>(sum >> (8 * i));
    }
}

void test_round_trip() {
    std::vector<uint8_t> const bytes = sample_file();
    std::expected<TensorFile, std::string> const file = parse_tensor_file(bytes);
    CHECK(file.has_value());
    if (!file) {
        return;
    }
    CHECK(file->producer == "test");
    CHECK(file->records.size() == 2);
    CHECK(same(file->records[0], sample_record(7)));
    CHECK(file->records[1].picture == 8);
    CHECK(file->records[1].tensors.empty());
    Tensor const* modes = file->records[0].find("top_modes");
    CHECK(modes != nullptr);
    if (modes != nullptr) {
        CHECK(modes->dtype() == DType::I16);
        CHECK(modes->values<int16_t>()[0] == -32768);
    }
    CHECK(file->records[0].find("absent") == nullptr);
}

void test_files() {
    std::string const path = "tensor_file_test.svnt";
    {
        std::expected<TensorFileWriter, std::string> writer =
            TensorFileWriter::create(path, "replay");
        CHECK(writer.has_value());
        if (!writer) {
            return;
        }
        for (uint64_t p = 0; p < 3; ++p) {
            CHECK(writer->write(sample_record(p)).has_value());
        }
        PictureTensors bad = sample_record(3);
        bad.tensors[0].shape = {5};
        std::expected<void, std::string> const refused = writer->write(bad);
        CHECK(failed_with(refused, "split_probability"));
    }
    std::expected<TensorFileReader, std::string> reader = TensorFileReader::open(path);
    CHECK(reader.has_value());
    if (reader) {
        CHECK(reader->producer() == "replay");
        for (uint64_t p = 0; p < 3; ++p) {
            std::expected<std::optional<PictureTensors>, std::string> const record = reader->next();
            CHECK(record.has_value() && record->has_value() && same(**record, sample_record(p)));
        }
        std::expected<std::optional<PictureTensors>, std::string> const end = reader->next();
        CHECK(end.has_value());
        CHECK(end.value_or(std::optional<PictureTensors>{PictureTensors{}}) == std::nullopt);
    }
    // A file cut inside its last record.
    std::FILE* f = std::fopen(path.c_str(), "r+b");
    CHECK(f != nullptr);
    if (f != nullptr) {
        CHECK(std::fseek(f, 0, SEEK_END) == 0);
        long const size = std::ftell(f);
        CHECK(std::fclose(f) == 0);
        CHECK(std::rename(path.c_str(), (path + ".old").c_str()) == 0);
        std::FILE* in = std::fopen((path + ".old").c_str(), "rb");
        std::FILE* out = std::fopen(path.c_str(), "wb");
        std::vector<uint8_t> all(static_cast<size_t>(size));
        CHECK(std::fread(all.data(), 1, all.size(), in) == all.size());
        CHECK(std::fwrite(all.data(), 1, all.size() - 3, out) == all.size() - 3);
        CHECK(std::fclose(in) == 0);
        CHECK(std::fclose(out) == 0);
        std::expected<TensorFileReader, std::string> cut = TensorFileReader::open(path);
        CHECK(cut.has_value());
        if (cut) {
            CHECK(cut->next().has_value());
            CHECK(cut->next().has_value());
            std::expected<std::optional<PictureTensors>, std::string> const last = cut->next();
            CHECK(failed_with(last, "record 2"));
        }
        CHECK(std::remove((path + ".old").c_str()) == 0);
    }
    CHECK(std::remove(path.c_str()) == 0);
    CHECK(!TensorFileReader::open("no/such/file.svnt").has_value());
    CHECK(!TensorFileWriter::create("no/such/dir/file.svnt", "x").has_value());
    CHECK(!TensorFileWriter::create("unused.svnt", std::string(32, 'p')).has_value());
}

void test_python_file() {
    std::expected<TensorFile, std::string> const file = parse_tensor_file(python_file);
    CHECK(file.has_value());
    if (!file) {
        std::println(stderr, "{}", file.error());
        return;
    }
    CHECK(file->producer == "nn_export.py vectors");
    CHECK(file->records.size() == 25);
    PictureTensors const& first = file->records.front();
    CHECK(first.picture == 0);
    CHECK(first.find("int_scores")->dtype() == DType::I16);
    CHECK(first.find("float_scores")->dtype() == DType::F32);
    CHECK(first.find("bit_depth")->dtype() == DType::U8);
    CHECK(first.find("int_scores")->shape.size() == 2);
}

void test_rejected() {
    std::vector<uint8_t> const good = sample_file();
    constexpr size_t first = 40; // the first record
    constexpr size_t tensor = first + 4 + 12; // its first tensor
    auto const edited = [&](size_t at, uint8_t value, bool reseal) {
        std::vector<uint8_t> bytes = good;
        bytes[at] = value;
        if (reseal) {
            reseal_record(bytes, first);
        }
        return bytes;
    };
    expect_rejected({}, "magic");
    expect_rejected(edited(0, 'X', false), "magic");
    expect_rejected(edited(4, 9, false), "version 9");
    expect_rejected(edited(8 + 2, 0x01, false), "producer");
    expect_rejected(edited(tensor + 40, 1, false), "checksum");
    expect_rejected(edited(tensor, 0, true), "name is empty");
    expect_rejected(edited(tensor + 32, 9, true), "unknown dtype 9");
    expect_rejected(edited(tensor + 33, 0, true), "rank 0");
    expect_rejected(edited(tensor + 33, 5, true), "rank 5");
    expect_rejected(edited(tensor + 36, 0, true), "dimension 0 is 0");
    expect_rejected(edited(tensor + 44, 1, true), "dimension 2 is 1");
    expect_rejected(edited(tensor + 36, 200, true), "do not fit");
    // The second tensor renamed to the first's name.
    std::vector<uint8_t> twin = sample_file();
    size_t const second = tensor + 52 + 6;
    std::ranges::copy(
        std::span<uint8_t const>(good).subspan(tensor, 32),
        twin.begin() + static_cast<ptrdiff_t>(second)
    );
    reseal_record(twin, first);
    expect_rejected(twin, "two tensors named 'split_probability'");
    // Fewer tensors than the record holds: bytes left over.
    expect_rejected(edited(first + 12, 5, true), "bytes after the last tensor");
    std::vector<uint8_t> cut = sample_file();
    cut.resize(cut.size() - 2);
    expect_rejected(cut, "record 1");
    cut.resize(40 + 2);
    expect_rejected(cut, "inside its size");
}

void test_validity() {
    CHECK(tensor_valid(Tensor{.name = "a", .shape = {2}, .data = std::vector<float>{1, 2}}));
    CHECK(!tensor_valid(Tensor{.name = "", .shape = {2}, .data = std::vector<float>{1, 2}}));
    CHECK(!tensor_valid(
        Tensor{.name = std::string(32, 'n'), .shape = {2}, .data = std::vector<float>{1, 2}}
    ));
    CHECK(!tensor_valid(Tensor{.name = "a", .shape = {}, .data = std::vector<float>{}}));
    CHECK(!tensor_valid(
        Tensor{.name = "a", .shape = {1, 1, 1, 1, 2}, .data = std::vector<float>{1, 2}}
    ));
    CHECK(!tensor_valid(Tensor{.name = "a", .shape = {0}, .data = std::vector<float>{}}));
    CHECK(!tensor_valid(Tensor{.name = "a", .shape = {3}, .data = std::vector<float>{1, 2}}));
}

} // namespace

int main() {
    test_round_trip();
    test_files();
    test_python_file();
    test_rejected();
    test_validity();
    return check_result();
}
