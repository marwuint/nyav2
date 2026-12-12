#include "Codec/delta_q.hpp"

#include "Codec/loop_filter.hpp"
#include "Codec/picture_control.hpp"
#include "Codec/rd_cost.hpp"
#include "Codec/sequence_control.hpp"

#include <algorithm>
#include <bit>
#include <cstddef>
#include <cstdlib>
#include <optional>
#include <span>
#include <utility>
#include <vector>

namespace nyav2 {

namespace {

// The lambda scale of a prior, in sixteenths; 16 for none.
[[nodiscard]] int lambda_scale(SuperblockCell const& cell) {
    return cell.lambda_scale_q4 == no_entry || cell.lambda_scale_q4 == 0 ? 16
                                                                         : cell.lambda_scale_q4;
}

[[nodiscard]] std::vector<QindexQuantizer> build_qindex_quantizers(BitDepth const depth) {
    std::vector<QindexQuantizer> table(static_cast<size_t>(max_qindex(depth)) + 1);
    for (int qindex = 0; qindex <= max_qindex(depth); ++qindex) {
        table[static_cast<size_t>(qindex)] = {
            .rdmult = rd_multiplier(qindex, depth),
            .tables = build_quantizer(qindex, depth, {}),
        };
    }
    return table;
}

} // namespace

std::span<QindexQuantizer const> qindex_quantizers(BitDepth const depth) {
    // Each is built once, by whichever thread asks first, and only read after.
    switch (depth) {
    case BitDepth::Eight: {
        static std::vector<QindexQuantizer> const eight = build_qindex_quantizers(depth);
        return eight;
    }
    case BitDepth::Ten: {
        static std::vector<QindexQuantizer> const ten = build_qindex_quantizers(depth);
        return ten;
    }
    case BitDepth::Twelve: {
        static std::vector<QindexQuantizer> const twelve = build_qindex_quantizers(depth);
        return twelve;
    }
    }
    std::unreachable();
}

std::optional<uint8_t> choose_delta_q_res(std::span<SuperblockCell const> const layer) {
    unsigned shift = max_delta_q_res;
    bool any = false;
    for (SuperblockCell const& cell : layer) {
        if (cell.qindex_offset != 0) {
            any = true;
            auto const magnitude = static_cast<unsigned>(std::abs(cell.qindex_offset));
            shift = std::min(shift, static_cast<unsigned>(std::countr_zero(magnitude)));
        }
    }
    if (!any) {
        return std::nullopt;
    }
    return static_cast<uint8_t>(shift);
}

int lattice_qindex(int base, int offset, int res, BitDepth depth) {
    int const step = static_cast<int>(1U << static_cast<unsigned>(res));
    // Round the offset to the nearest step, halves away from zero.
    int const steps = offset >= 0 ? (offset + (step / 2)) / step : -((-offset + (step / 2)) / step);
    int const lowest = -((base - 1) / step);
    int const highest = (max_qindex(depth) - base) / step;
    return base + (std::clamp(steps, lowest, highest) * step);
}

std::span<SuperblockCell const> superblock_layer(
    SequenceControl const& sequence,
    PictureControl const& picture
) {
    auto const count = static_cast<size_t>(sequence.superblock_count());
    // A map for another picture size or superblock size is ignored, as the policy does.
    if (DecisionMap const* const map = picture.decision_map;
        map != nullptr && map->mi_rows == sequence.mi_rows && map->mi_cols == sequence.mi_cols
        && map->superblock_mi == sequence.superblock_size_mi && map->superblocks.size() == count) {
        return map->superblocks;
    }
    if (picture.superblock_priors.size() == count) {
        return picture.superblock_priors;
    }
    return {};
}

void prepare_superblock_quantizers(SequenceControl const& sequence, PictureControl& picture) {
    auto const count = static_cast<size_t>(sequence.superblock_count());
    std::span<SuperblockCell const> const layer = superblock_layer(sequence, picture);
    bool const offsets = sequence.lookahead_tools.delta_q && !layer.empty();
    picture.delta_q_res = offsets ? choose_delta_q_res(layer) : std::nullopt;
    int const res = picture.delta_q_res.value_or(0);
    // The lambda scales are the priors' alone: a decision map's reach the search through the
    // map policy.
    bool const priors = picture.superblock_priors.size() == count;
    std::span<QindexQuantizer const> const quantizers = qindex_quantizers(sequence.bit_depth);
    picture.superblock_quantizers.resize(count);
    for (size_t i = 0; i < count; ++i) {
        int const qindex =
            picture.delta_q_res
                ? lattice_qindex(picture.qindex, layer[i].qindex_offset, res, sequence.bit_depth)
                : picture.qindex;
        QindexQuantizer const& entry = quantizers[static_cast<size_t>(qindex)];
        int const scale = priors ? lambda_scale(picture.superblock_priors[i]) : 16;
        picture.superblock_quantizers[i] = {
            .qindex = qindex,
            .coded_qindex = qindex,
            .rdmult =
                scaled_rd_multiplier(apply_lambda_factor(entry.rdmult, picture.lambda.mode), scale),
            .tables = &entry.tables,
        };
        // Plane deltas change the steps but leave the picture's luma AC lambda alone.
        if (!sequence.offset_tables.empty()) {
            picture.superblock_quantizers[i].tables =
                &sequence.offset_tables[static_cast<size_t>(qindex)];
        }
    }
}

void settle_delta_q(SequenceControl const& sequence, PictureControl& picture) {
    if (!picture.delta_q_res) {
        return;
    }
    CodingState& coding = *picture.coding;
    for (TileRect const& tile : sequence.tiles) {
        // decode_tile sets CurrentQIndex to base_q_idx.
        int current = picture.qindex;
        for (int sb_row = tile.sb_row_begin; sb_row < tile.sb_row_end; ++sb_row) {
            for (int sb_col = tile.sb_col_begin; sb_col < tile.sb_col_end; ++sb_col) {
                auto const index = static_cast<size_t>(sequence.superblock_index(sb_row, sb_col));
                SuperblockQuantizer& quantizer = picture.superblock_quantizers[index];
                int const mi_row = sb_row * sequence.superblock_size_mi;
                int const mi_col = sb_col * sequence.superblock_size_mi;
                BlockModeInfo const* const first =
                    coding.mode_info.find(PlaneGroup::Luma, mi_row, mi_col);
                NY_ASSERT(first != nullptr);
                // read_delta_qindex: !(MiSize == SbSize && skip_flag).
                if (first->size == sequence.superblock_size && first->skip) {
                    if (current != quantizer.qindex) {
                        // Without residual the block's samples do not depend on the quantizer;
                        // its edges are deblocked at the CurrentQIndex it inherits.
                        record_filter_block(
                            sequence,
                            coding.filters.facts,
                            {.mi_row = mi_row, .mi_col = mi_col, .size = first->size},
                            current,
                            true
                        );
                    }
                } else {
                    current = quantizer.qindex;
                }
                quantizer.coded_qindex = current;
            }
        }
    }
}

} // namespace nyav2
