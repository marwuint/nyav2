#pragma once

#include "Codec/decision_map.hpp"
#include "Common/qindex.hpp"
#include "Common/sample.hpp"
#include "Globals/contracts.hpp"
#include "Quant/quantize.hpp"

#include <cstdint>
#include <optional>
#include <span>

// Delta q (AV2 spec 5.18.6.3 delta_q_params, 5.20.5.11 read_delta_qindex): each superblock
// codes CurrentQIndex as a step of `1 << delta_q_res` from the previous superblock in the tile.
// Offsets come from the decision map's superblock layer when it fits the picture, else from the
// picture's priors. Each target lies on that lattice from base_q_idx inside [1, MaxQ], so any
// target is reachable without the decoder's clipping. A superblock coded as one skipped block
// of its size reads no delta and keeps the previous CurrentQIndex.

namespace nyav2 {

struct PictureControl;
class SequenceControl;

inline constexpr int max_delta_q_res = 3;

struct QindexQuantizer {
    int64_t rdmult = 0;
    QuantizerTables tables;
};

// One entry per quantizer index from 0 to max_qindex(depth). Built once per process and never
// written again.
[[nodiscard]] std::span<QindexQuantizer const> qindex_quantizers(BitDepth depth);

struct SuperblockQuantizer {
    // The quantizer index the search quantizes the superblock's blocks at.
    int qindex = 0;
    // CurrentQIndex after the superblock: `qindex`, or the previous superblock's when this one
    // reads no delta.
    int coded_qindex = 0;
    // The lambda of `qindex` times the picture's factor (`PictureControl::lambda`), scaled by
    // the superblock's prior, before the policy's scale.
    int64_t rdmult = 0;
    // The tables of `qindex`, shared across sequences unless plane offsets are set.
    QuantizerTables const* tables = nullptr;
};

// delta_q_res for the superblock offsets of `layer` from base_q_idx: none when every offset is
// 0, else the largest shift up to `max_delta_q_res` that divides every offset.
[[nodiscard]] std::optional<uint8_t> choose_delta_q_res(std::span<SuperblockCell const> layer);

// The quantizer index a superblock with `offset` from `base` is coded at with steps of
// `1 << res`: the lattice point nearest `base + offset` inside [1, max_qindex(depth)].
[[nodiscard]] int lattice_qindex(int base, int offset, int res, BitDepth depth) NY_PRE(
    base >= 1 && base <= max_qindex(depth)
) NY_PRE(res >= 0 && res <= max_delta_q_res);

// The superblock layer of a picture's offsets: the decision map's when it fits the picture, else
// the picture's priors; null for neither.
[[nodiscard]] std::span<SuperblockCell const> superblock_layer(
    SequenceControl const& sequence,
    PictureControl const& picture
);

// After `picture.qindex` and the decision map are known.
void prepare_superblock_quantizers(SequenceControl const& sequence, PictureControl& picture);

// After mode decision and before the in-loop filters, in tile order. A superblock that reads no
// delta deblocks at the CurrentQIndex it inherits.
void settle_delta_q(SequenceControl const& sequence, PictureControl& picture);

} // namespace nyav2
