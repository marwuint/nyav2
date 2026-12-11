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

// AV2 spec 5.4.8 and 5.18.6.1. The stream carries frame deltas only.
bool valid_offsets(QuantDeltas const& offsets, ChromaFormat format) {
    for (int const value : {offsets.y_dc, offsets.u_dc, offsets.u_ac, offsets.v_dc, offsets.v_ac}) {
        if (value < -64 || value > 63) {
            return false;
        }
    }
    bool const chroma =
        offsets.u_dc != 0 || offsets.u_ac != 0 || offsets.v_dc != 0 || offsets.v_ac != 0;
    return (!chroma || format != ChromaFormat::Yuv400) && offsets.base_y_dc == 0
           && offsets.base_uv_dc == 0 && offsets.base_uv_ac == 0;
}

void build_offset_tables(SequenceControl& sequence) {
    auto const& offsets = sequence.decisions.offsets;
    if (offsets.y_dc == 0 && offsets.u_dc == 0 && offsets.u_ac == 0 && offsets.v_dc == 0
        && offsets.v_ac == 0) {
        return;
    }
    int const top = max_qindex(sequence.bit_depth);
    sequence.offset_tables.reserve(static_cast<size_t>(top) + 1);
    for (int q = 0; q <= top; ++q) {
        sequence.offset_tables.push_back(build_quantizer(q, sequence.bit_depth, offsets));
    }
}

void set_offset_flags(TransformQuantEntropyTools& tools, QuantDeltas const& offsets) {
    tools.separate_uv_delta_q = offsets.u_dc != offsets.v_dc || offsets.u_ac != offsets.v_ac;
    tools.equal_ac_dc_q =
        offsets.y_dc == 0 && offsets.u_dc == offsets.u_ac && offsets.v_dc == offsets.v_ac;
    tools.y_dc_delta_q_enabled = offsets.y_dc != 0;
    tools.uv_dc_delta_q_enabled = !tools.equal_ac_dc_q && (offsets.u_dc != 0 || offsets.v_dc != 0);
    tools.uv_ac_delta_q_enabled = offsets.u_ac != 0 || offsets.v_ac != 0;
}

QuantizationParams frame_quantization(int qindex, QuantDeltas const& offsets) {
    return {
        .base_q_idx = static_cast<uint16_t>(qindex),
        .delta_q_y_dc = static_cast<int8_t>(offsets.y_dc),
        .delta_q_u_dc = static_cast<int8_t>(offsets.u_dc),
        .delta_q_u_ac = static_cast<int8_t>(offsets.u_ac),
        .delta_q_v_dc = static_cast<int8_t>(offsets.v_dc),
        .delta_q_v_ac = static_cast<int8_t>(offsets.v_ac),
    };
}

QmLevels frame_qm_levels(SequenceControl const& sequence, int base_qindex) {
    uint8_t const y = matrix_level(base_qindex, sequence.bit_depth);
    auto const& offsets = sequence.decisions.offsets;
    return {
        .y = y,
        .u = matrix_level(base_qindex + offsets.u_ac, sequence.bit_depth),
        .v = matrix_level(base_qindex + offsets.v_ac, sequence.bit_depth),
    };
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
