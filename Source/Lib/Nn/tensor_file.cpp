#include "Nn/tensor_file.hpp"

#include "Nn/byte_io.hpp"

#include <algorithm>
#include <array>
#include <format>
#include <utility>

namespace nyav2 {

namespace {

constexpr std::array<uint8_t, 4> tensor_magic = {'S', 'V', 'N', 'T'};
constexpr size_t header_size = 8 + tensor_name_size;

[[nodiscard]] size_t dtype_size(DType dtype) {
    switch (dtype) {
    case DType::U8:
    case DType::I8:
        return 1;
    case DType::I16:
    case DType::U16:
        return 2;
    case DType::I32:
    case DType::F32:
        return 4;
    }
    return 0;
}

[[nodiscard]] TensorData empty_data(DType dtype) {
    switch (dtype) {
    case DType::U8:
        return std::vector<uint8_t>{};
    case DType::I8:
        return std::vector<int8_t>{};
    case DType::I16:
        return std::vector<int16_t>{};
    case DType::I32:
        return std::vector<int32_t>{};
    case DType::F32:
        return std::vector<float>{};
    case DType::U16:
        return std::vector<uint16_t>{};
    }
    return std::vector<uint8_t>{};
}

[[nodiscard]] size_t product(std::span<int const> shape) {
    size_t n = 1;
    for (int const d : shape) {
        n *= static_cast<size_t>(d);
    }
    return n;
}

[[nodiscard]] std::expected<Tensor, std::string> decode_tensor(ByteReader& reader) {
    Tensor tensor;
    if (!reader.name(tensor_name_size, tensor.name) || tensor.name.empty()) {
        return parse_error("a tensor name is empty or not NUL-terminated printable ASCII");
    }
    auto const dtype = reader.read<uint8_t>();
    int const rank = reader.read<uint8_t>();
    reader.skip(2);
    std::array<uint32_t, 4> dims{};
    for (uint32_t& d : dims) {
        d = reader.read<uint32_t>();
    }
    if (!reader.ok()) {
        return parse_error(std::format("tensor '{}': record ends inside its header", tensor.name));
    }
    if (dtype < 1 || dtype > 6) {
        return parse_error(std::format("tensor '{}': unknown dtype {}", tensor.name, dtype));
    }
    if (rank < 1 || rank > tensor_max_rank) {
        return parse_error(std::format("tensor '{}': rank {} outside [1, 4]", tensor.name, rank));
    }
    for (int i = 0; i < tensor_max_rank; ++i) {
        uint32_t const d = dims[static_cast<size_t>(i)];
        if (i < rank ? (d == 0 || d > tensor_max_dimension) : d != 0) {
            return parse_error(std::format("tensor '{}': dimension {} is {}", tensor.name, i, d));
        }
        if (i < rank) {
            tensor.shape.push_back(static_cast<int>(d));
        }
    }
    auto const type = static_cast<DType>(dtype);
    size_t const count = product(tensor.shape);
    if (count > reader.remaining() / dtype_size(type)) {
        return parse_error(
            std::format("tensor '{}': {} elements do not fit the record", tensor.name, count)
        );
    }
    tensor.data = empty_data(type);
    std::visit(
        [&](auto& values) {
            using T = std::remove_cvref_t<decltype(values)>::value_type;
            values.resize(count);
            for (T& v : values) {
                v = reader.read<T>();
            }
        },
        tensor.data
    );
    return tensor;
}

// One record without its leading size field.
[[nodiscard]] std::expected<PictureTensors, std::string> decode_record(
    std::span<uint8_t const> record
) {
    if (record.size() < 16) {
        return parse_error("record shorter than its fixed fields");
    }
    std::span<uint8_t const> const body = record.first(record.size() - 4);
    ByteReader tail(record.last(4));
    if (fnv1a(body) != tail.read<uint32_t>()) {
        return parse_error("record checksum does not match: the file is corrupt");
    }
    ByteReader reader(body);
    PictureTensors out;
    out.picture = reader.read<uint64_t>();
    auto const count = reader.read<uint32_t>();
    for (uint32_t i = 0; i < count; ++i) {
        std::expected<Tensor, std::string> tensor = decode_tensor(reader);
        if (!tensor) {
            return parse_error(std::format("picture {}: {}", out.picture, tensor.error()));
        }
        if (out.find(tensor->name) != nullptr) {
            return parse_error(
                std::format("picture {}: two tensors named '{}'", out.picture, tensor->name)
            );
        }
        out.tensors.push_back(std::move(*tensor));
    }
    if (reader.remaining() != 0) {
        return parse_error(
            std::format(
                "picture {}: {} bytes after the last tensor",
                out.picture,
                reader.remaining()
            )
        );
    }
    return out;
}

[[nodiscard]] std::expected<std::string, std::string> decode_header(
    std::span<uint8_t const> bytes
) {
    ByteReader reader(bytes);
    if (bytes.size() < header_size || !std::ranges::equal(reader.bytes(4), tensor_magic)) {
        return parse_error("not a tensor file: the magic is not SVNT");
    }
    auto const version = reader.read<uint16_t>();
    if (version != tensor_file_version) {
        return parse_error(
            std::format(
                "tensor file version {}; this build reads version {}",
                version,
                tensor_file_version
            )
        );
    }
    reader.skip(2);
    std::string producer;
    if (!reader.name(tensor_name_size, producer)) {
        return parse_error("producer name is not NUL-terminated printable ASCII");
    }
    return producer;
}

[[nodiscard]] uint32_t record_size(std::span<uint8_t const> four) {
    ByteReader reader(four);
    return reader.read<uint32_t>();
}

} // namespace

size_t Tensor::element_count() const {
    return std::visit(
        [](auto const& values) {
            return values.size();
        },
        data
    );
}

Tensor const* PictureTensors::find(std::string_view name) const {
    auto const it = std::ranges::find(tensors, name, &Tensor::name);
    return it == tensors.end() ? nullptr : &*it;
}

bool tensor_valid(Tensor const& tensor) {
    bool const name_ok = !tensor.name.empty() && tensor.name.size() < tensor_name_size
                         && std::ranges::all_of(
                             tensor.name,
                             [](char c) {
                                 return c >= 0x20 && c <= 0x7E;
                             }
                         );
    bool const shape_ok = !tensor.shape.empty()
                          && std::cmp_less_equal(tensor.shape.size(), tensor_max_rank)
                          && std::ranges::all_of(tensor.shape, [](int d) {
                                 return d > 0 && std::cmp_less_equal(d, tensor_max_dimension);
                             });
    return name_ok && shape_ok && product(tensor.shape) == tensor.element_count();
}

std::vector<uint8_t> encode_tensor_file_header(std::string const& producer) {
    std::vector<uint8_t> out;
    ByteWriter w(out);
    w.bytes(tensor_magic);
    w.write(tensor_file_version);
    w.write(uint16_t{0});
    w.name(producer, tensor_name_size);
    return out;
}

void encode_tensor_record(std::vector<uint8_t>& out, PictureTensors const& record) {
    size_t const size_at = out.size();
    ByteWriter w(out);
    w.write(uint32_t{0});
    size_t const body_at = out.size();
    w.write(record.picture);
    w.write(static_cast<uint32_t>(record.tensors.size()));
    for (Tensor const& tensor : record.tensors) {
        NY_ASSERT(tensor_valid(tensor));
        w.name(tensor.name, tensor_name_size);
        w.write(static_cast<uint8_t>(tensor.dtype()));
        w.write(static_cast<uint8_t>(tensor.shape.size()));
        w.write(uint16_t{0});
        for (size_t i = 0; i < tensor_max_rank; ++i) {
            w.write(i < tensor.shape.size() ? static_cast<uint32_t>(tensor.shape[i]) : uint32_t{0});
        }
        std::visit(
            [&](auto const& values) {
                for (auto const v : values) {
                    w.write(v);
                }
            },
            tensor.data
        );
    }
    uint32_t const checksum = fnv1a(std::span<uint8_t const>(out).subspan(body_at));
    w.write(checksum);
    auto const size = static_cast<uint32_t>(out.size() - body_at);
    for (size_t i = 0; i < 4; ++i) {
        out[size_at + i] = static_cast<uint8_t>(size >> (8 * i));
    }
}

std::expected<TensorFile, std::string> parse_tensor_file(std::span<uint8_t const> bytes) {
    std::expected<std::string, std::string> producer = decode_header(bytes);
    if (!producer) {
        return parse_error(producer.error());
    }
    TensorFile file{.producer = std::move(*producer), .records = {}};
    size_t at = header_size;
    while (at < bytes.size()) {
        if (bytes.size() - at < 4) {
            return parse_error(
                std::format("record {}: file ends inside its size", file.records.size())
            );
        }
        size_t const size = record_size(bytes.subspan(at, 4));
        if (size > bytes.size() - at - 4) {
            return parse_error(std::format("record {}: file ends inside it", file.records.size()));
        }
        std::expected<PictureTensors, std::string> record =
            decode_record(bytes.subspan(at + 4, size));
        if (!record) {
            return parse_error(std::format("record {}: {}", file.records.size(), record.error()));
        }
        file.records.push_back(std::move(*record));
        at += 4 + size;
    }
    return file;
}

std::expected<TensorFileWriter, std::string> TensorFileWriter::create(
    std::string const& path,
    std::string const& producer
) {
    if (producer.size() >= tensor_name_size) {
        return parse_error(std::format("producer name longer than {} bytes", tensor_name_size - 1));
    }
    File file(std::fopen(path.c_str(), "wb"), std::fclose);
    if (!file) {
        return parse_error(std::format("cannot create tensor file {}", path));
    }
    std::vector<uint8_t> const header = encode_tensor_file_header(producer);
    if (std::fwrite(header.data(), 1, header.size(), file.get()) != header.size()) {
        return parse_error(std::format("cannot write tensor file {}", path));
    }
    return TensorFileWriter(std::move(file));
}

std::expected<void, std::string> TensorFileWriter::write(PictureTensors const& record) {
    for (Tensor const& tensor : record.tensors) {
        if (!tensor_valid(tensor)) {
            return parse_error(
                std::format(
                    "picture {}: tensor '{}' has a bad name or shape",
                    record.picture,
                    tensor.name
                )
            );
        }
    }
    buffer_.clear();
    encode_tensor_record(buffer_, record);
    if (std::fwrite(buffer_.data(), 1, buffer_.size(), file_.get()) != buffer_.size()
        || std::fflush(file_.get()) != 0) {
        return parse_error(std::format("picture {}: write failed", record.picture));
    }
    return {};
}

std::expected<TensorFileReader, std::string> TensorFileReader::open(std::string const& path) {
    File file(std::fopen(path.c_str(), "rb"), std::fclose);
    if (!file) {
        return parse_error(std::format("cannot open tensor file {}", path));
    }
    std::array<uint8_t, header_size> header{};
    if (std::fread(header.data(), 1, header.size(), file.get()) != header.size()) {
        return parse_error(std::format("{}: shorter than a tensor file header", path));
    }
    std::expected<std::string, std::string> producer = decode_header(header);
    if (!producer) {
        return parse_error(std::format("{}: {}", path, producer.error()));
    }
    TensorFileReader reader(std::move(file));
    reader.producer_ = std::move(*producer);
    return reader;
}

std::expected<std::optional<PictureTensors>, std::string> TensorFileReader::next() {
    std::array<uint8_t, 4> size_bytes{};
    size_t const got = std::fread(size_bytes.data(), 1, size_bytes.size(), file_.get());
    if (got == 0 && std::feof(file_.get()) != 0) {
        return std::optional<PictureTensors>{};
    }
    if (got != size_bytes.size()) {
        return parse_error(std::format("record {}: file ends inside its size", records_));
    }
    size_t const size = record_size(size_bytes);
    if (size > tensor_max_record_size) {
        return parse_error(std::format("record {}: {} bytes, more than the limit", records_, size));
    }
    buffer_.resize(size);
    if (std::fread(buffer_.data(), 1, size, file_.get()) != size) {
        return parse_error(std::format("record {}: file ends inside it", records_));
    }
    std::expected<PictureTensors, std::string> record = decode_record(buffer_);
    if (!record) {
        return parse_error(std::format("record {}: {}", records_, record.error()));
    }
    ++records_;
    return std::optional<PictureTensors>(std::move(*record));
}

} // namespace nyav2
