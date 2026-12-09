#pragma once

#include "Globals/contracts.hpp"

#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <expected>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <variant>
#include <vector>

// Tensors that a producer outside the encoder hands to it: a large model running a picture
// ahead in another process (possibly on a GPU), a Python script, or a recording of any policy's
// priors for replay. What the tensors mean (a decision map on a fixed grid, top-K modes, a
// motion field) is up to the consumer; this is only the container and its I/O.
//
// Tensor file, version 1. Little-endian, no padding.
//
//   Header, 40 bytes:  "SVNT" | u16 version | u16 0 | char producer[32] (NUL-padded)
//   Records until the end of the file, one per picture:
//     u32 size of the rest of the record, checksum included
//     | u64 picture (display order) | u32 tensor count
//     | per tensor: char name[32] | u8 dtype | u8 rank (1 to 4) | u16 0 | u32 dims[4] (unused 0)
//                   | the elements, row-major
//     | u32 FNV-1a of the bytes from `picture` to the end of the last tensor
//
// A writer appends and flushes one record at a time and a reader reads them in order, so the
// file can also be a pipe between a producer process and the encoder. tools/nn_export.py reads
// and writes the same format.

namespace nyav2 {

inline constexpr uint16_t tensor_file_version = 1;
inline constexpr size_t tensor_name_size = 32;
inline constexpr int tensor_max_rank = 4;
inline constexpr size_t tensor_max_dimension = size_t{1} << 24U;
inline constexpr size_t tensor_max_record_size = size_t{1} << 30U;

enum class DType : uint8_t {
    U8 = 1,
    I8 = 2,
    I16 = 3,
    I32 = 4,
    F32 = 5,
    U16 = 6,
};

// The elements of a tensor. The alternative held is the element type.
using TensorData = std::variant<
    std::vector<uint8_t>,
    std::vector<int8_t>,
    std::vector<int16_t>,
    std::vector<int32_t>,
    std::vector<float>,
    std::vector<uint16_t>>;

// A named tensor of one to four dimensions, row-major.
struct Tensor {
    std::string name;
    std::vector<int> shape;
    TensorData data;

    [[nodiscard]] DType dtype() const {
        return static_cast<DType>(data.index() + 1);
    }

    [[nodiscard]] size_t element_count() const;

    template<typename T>
    [[nodiscard]] bool holds() const {
        return std::holds_alternative<std::vector<T>>(data);
    }

    template<typename T>
    [[nodiscard]] std::span<T const> values() const NY_PRE(holds<T>()) {
        std::vector<T> const* values = std::get_if<std::vector<T>>(&data);
        if (values == nullptr) {
            std::unreachable();
        }
        return *values;
    }
};

// Every tensor of one picture.
struct PictureTensors {
    uint64_t picture = 0;
    std::vector<Tensor> tensors;

    // Null when no tensor has this name.
    [[nodiscard]] Tensor const* find(std::string_view name) const;
};

// A whole tensor file in memory.
struct TensorFile {
    std::string producer;
    std::vector<PictureTensors> records;
};

// True when a tensor can be written: a name of at most 31 printable ASCII bytes, one to four
// positive dimensions, and as many elements as the shape says.
[[nodiscard]] bool tensor_valid(Tensor const& tensor);

[[nodiscard]] std::vector<uint8_t> encode_tensor_file_header(std::string const& producer) NY_PRE(
    producer.size() < tensor_name_size
);

// Appends one record. Every tensor must satisfy `tensor_valid`, with names unique in the record.
void encode_tensor_record(std::vector<uint8_t>& out, PictureTensors const& record);

// Parses and validates a whole file image. The message names the record and the problem.
[[nodiscard]] std::expected<TensorFile, std::string> parse_tensor_file(
    std::span<uint8_t const> bytes
);

class TensorFileWriter {
  public:
    [[nodiscard]] static std::expected<TensorFileWriter, std::string> create(
        std::string const& path,
        std::string const& producer
    );

    // Appends one record and flushes it, so a reader of a pipe sees it at once.
    [[nodiscard]] std::expected<void, std::string> write(PictureTensors const& record);

  private:
    using File = std::unique_ptr<std::FILE, int (*)(std::FILE*)>;

    explicit TensorFileWriter(File file)
        : file_(std::move(file)) {}

    File file_;
    std::vector<uint8_t> buffer_;
};

class TensorFileReader {
  public:
    [[nodiscard]] static std::expected<TensorFileReader, std::string> open(std::string const& path);

    [[nodiscard]] std::string const& producer() const {
        return producer_;
    }

    // The next record, or nullopt at the end of the file.
    [[nodiscard]] std::expected<std::optional<PictureTensors>, std::string> next();

  private:
    using File = std::unique_ptr<std::FILE, int (*)(std::FILE*)>;

    explicit TensorFileReader(File file)
        : file_(std::move(file)) {}

    File file_;
    std::string producer_;
    std::vector<uint8_t> buffer_;
    size_t records_ = 0;
};

} // namespace nyav2
