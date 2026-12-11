#include "Codec/frame_quantization.hpp"

#include "Codec/sequence_control.hpp"
#include "Common/qindex.hpp"
#include "Quant/qmatrix.hpp"

#include <algorithm>
#include <array>
#include <cstdint>

namespace nyav2 {

namespace {

// AVM's avm_get_qmlevel with its default range of five levels.
[[nodiscard]] constexpr uint8_t matrix_level(int qindex, BitDepth depth) {
    int const top = max_qindex(depth);
    return static_cast<uint8_t>(5 + ((5 * std::clamp(qindex, 0, top)) / (top + 1)));
}

static_assert(matrix_level(0, BitDepth::Eight) == 5 && matrix_level(255, BitDepth::Eight) == 9);
static_assert(matrix_level(151, BitDepth::Ten) == 7 && matrix_level(303, BitDepth::Ten) == 9);

} // namespace

QmLevels frame_qm_levels(SequenceControl const& sequence, int base_qindex) {
    uint8_t const y = matrix_level(base_qindex, sequence.bit_depth);
    return {.y = y, .u = y, .v = y};
}

QuantMatrices block_matrices(QmLevels levels, int plane, TxSize size, TxType type) {
    if (type >= TxType::Idtx) {
        return {};
    }
    static QmSet const matrices = QmSet::init(3);
    int const selected = std::array{levels.y, levels.u, levels.v}[static_cast<size_t>(plane)];
    return {
        .forward = matrices.qmatrix(selected, plane, size),
        .inverse = matrices.iqmatrix(selected, plane, size),
    };
}

} // namespace nyav2
