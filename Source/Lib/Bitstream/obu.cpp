// Copyright (c) 2021, Alliance for Open Media. All rights reserved.
// SPDX-License-Identifier: BSD-3-Clause-Clear
// Derived from avm: av2/encoder/bitstream.c (av2_write_obu_header),
// avm/src/avm_integer.c (avm_uleb_encode, avm_uleb_size_in_bytes)
#include "Bitstream/obu.hpp"

namespace nyav2 {

void write_obu_header(BitWriter& writer, ObuHeader const& header) {
    bool const extension = header.has_extension();
    writer.put_bit(extension);
    writer.put_literal(static_cast<uint32_t>(header.type), 5);
    writer.put_literal(header.tlayer_id, 2);
    if (extension) {
        writer.put_literal(header.mlayer_id, 3);
        writer.put_literal(header.xlayer_id, 5);
    }
}

size_t leb128_size(uint64_t value) {
    size_t size = 0;
    do {
        ++size;
        value >>= 7U;
    } while (value != 0);
    return size;
}

void write_leb128(std::vector<uint8_t>& out, uint64_t value) {
    size_t const size = leb128_size(value);
    for (size_t i = 0; i < size; ++i) {
        auto byte = static_cast<uint8_t>(value & 0x7FU);
        value >>= 7U;
        if (value != 0) {
            byte |= 0x80U;
        }
        out.push_back(byte);
    }
}

void write_obu(
    std::vector<uint8_t>& out,
    ObuHeader const& header,
    std::span<uint8_t const> const payload
) {
    BitWriter writer;
    write_obu_header(writer, header);
    std::span<uint8_t const> const header_bytes = writer.bytes();
    write_leb128(out, header_bytes.size() + payload.size());
    out.insert(out.end(), header_bytes.begin(), header_bytes.end());
    out.insert(out.end(), payload.begin(), payload.end());
}

} // namespace nyav2
