#pragma once

#include "Codec/decision_map.hpp"
#include "Common/qindex.hpp"
#include "Common/sample.hpp"
#include "Globals/contracts.hpp"
#include "Quant/quantize.hpp"

#include <cstdint>
#include <optional>
#include <span>

// Delta q (AV2 spec 5.18.6.3 delta_q_params, 5.20.5.11 read_delta_qindex): every superblock of
// a frame codes its quantizer index, CurrentQIndex, as a step of `1 << delta_q_res` from the
// previous superblock's in the tile, and the decoder dequantizes and deblocks each block at it
// (get_qindex, LumaQIndex).
//
// The offsets a picture codes come from a decision map's superblock layer when the map policy
// has a map for the picture, and otherwise from the picture's superblock priors, which the
// temporal dependency model fills a picture ahead (Codec/tpl.hpp). The encoder moves each
// superblock's target onto the lattice of `1 << delta_q_res` steps from base_q_idx inside
// [1, MaxQ], so any target is reachable from any other without the decoder's clipping. Only a
// superblock coded as one skipped block of its size reads no delta: it keeps the previous
// superblock's CurrentQIndex, which `settle_delta_q` finds once the picture is decided.

namespace nyav2 {

struct PictureControl;
class SequenceControl;

inline constexpr int max_delta_q_res = 3;

// The quantizer tables and lambda of one quantizer index.
struct QindexQuantizer {
    int64_t rdmult = 0;
    QuantizerTables tables;
};

// Those of every quantizer index from 0 to max_qindex(depth), built once per process when a
// picture first asks for that bit depth, and never written again.
[[nodiscard]] std::span<QindexQuantizer const> qindex_quantizers(BitDepth depth);

// What one superblock is coded with.
struct SuperblockQuantizer {
    // The quantizer index the search quantizes the superblock's blocks at.
    int qindex = 0;
    // CurrentQIndex after the superblock as the decoder derives it: `qindex`, or the previous
    // superblock's for one that reads no delta. Set by `settle_delta_q`.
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

// The superblock layer that sets a picture's offsets and lambda scales: the decision map's when
// it fits the picture, else the picture's priors; null for neither.
[[nodiscard]] std::span<SuperblockCell const> superblock_layer(
    SequenceControl const& sequence,
    PictureControl const& picture
);

// Per-picture setup, after `picture.qindex` and the decision map are known:
// `picture.delta_q_res` and one `SuperblockQuantizer` per superblock.
void prepare_superblock_quantizers(SequenceControl const& sequence, PictureControl& picture);

// After mode decision, before the in-loop filters: each superblock's `coded_qindex`, in tile
// order, and the quantizer index the deblocking filter reads in a superblock that reads no
// delta.
void settle_delta_q(SequenceControl const& sequence, PictureControl& picture);

} // namespace nyav2
