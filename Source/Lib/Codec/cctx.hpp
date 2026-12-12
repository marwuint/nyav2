#pragma once

#include "Common/sample.hpp"
#include "Entropy/tx_writer.hpp"

#include <span>

namespace nyav2 {

struct CctxSyntax {
    CctxContext context;
    CctxType type = CctxType::None;
};

// AV2 7.14.6. Rotate the coded rectangle of two chroma transforms in place. The forward
// rotation uses the transpose of the decoder's matrix.
enum class CctxDirection : uint8_t {
    Forward,
    Inverse,
};

void rotate_chroma(
    std::span<Coeff> u,
    std::span<Coeff> v,
    CctxType type,
    BitDepth depth,
    CctxDirection direction
) NY_PRE(is_valid(type)) NY_PRE(u.size() == v.size());

// The rotation that concentrates the most energy in U. None when keeping the two planes
// separate already concentrates at least as much energy in one of them.
[[nodiscard]] CctxType strongest_rotation(
    std::span<Coeff const> u,
    std::span<Coeff const> v
) NY_PRE(u.size() == v.size()) NY_PRE(u.size() <= 1024);

} // namespace nyav2
