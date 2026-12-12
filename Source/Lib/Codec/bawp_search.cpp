#include "Codec/bawp_search.hpp"

#include "Codec/decision_search.hpp"

#include <algorithm>
#include <cstdlib>
#include <utility>

namespace nyav2 {

bool brightness_change(ConstPlaneView src, ConstPlaneView ref, BitDepth depth) {
    // At most 16x16 samples in each of 16 cells. Require at least half the
    // cells to move by three 8-bit levels in the same direction.
    int const threshold = 3 * ((max_sample(depth) + 1) / 256);
    int direction = 0;
    for (int r = 0; r < 4; ++r) {
        for (int c = 0; c < 4; ++c) {
            int sum = 0;
            int count = 0;
            for (int y = src.height * r / 4; y < src.height * (r + 1) / 4;
                 y += (src.height + 63) / 64) {
                auto const s = src.row(y);
                auto const p = ref.row(y);
                for (int x = src.width * c / 4; x < src.width * (c + 1) / 4;
                     x += (src.width + 63) / 64) {
                    auto const index = static_cast<size_t>(x);
                    sum += s[index] - p[index];
                    ++count;
                }
            }
            if ((count != 0) && std::abs(sum) >= count * threshold) {
                direction += sum > 0 ? 1 : -1;
            }
        }
    }
    return std::abs(direction) >= 8;
}

// AV2 spec 7.13.3.25. Chroma uses the luma slope but its own offset.
BawpParams illumination_model(
    ConstPlaneView current,
    ConstPlaneView ref,
    BawpBlock const& block,
    Illumination const& settings
) {
    auto const& [choice, mode, distance, luma_alpha] = settings;
    if (block.chroma) {
        return bawp_params(current, ref, block, BawpAlpha::Chroma, luma_alpha);
    }
    if (choice == BawpChoice::Derived) {
        return bawp_params(current, ref, block, BawpAlpha::Derived, 0);
    }
    int const alpha = bawp_explicit_alpha(
        mode == PredictionMode::NearMv ? 0 : 2,
        distance,
        choice == BawpChoice::Brighter
    );
    return bawp_params(current, ref, block, BawpAlpha::Explicit, alpha);
}

namespace decision {

BawpBlock SuperblockSearch::illumination_block(
    PartitionBlock const& block,
    Mv mv,
    int plane
) const {
    int const sx = ss_x(plane);
    int const sy = ss_y(plane);
    auto const pos = bawp_reference_position(block.mi_row, block.mi_col, mv, {.x = sx, .y = sy});
    return {
        .x = block.mi_col * 4 / (1 + sx),
        .y = block.mi_row * 4 / (1 + sy),
        .width = block_width(block.size) / (1 + sx),
        .height = block_height(block.size) / (1 + sy),
        .ref_x = pos.x,
        .ref_y = pos.y,
        .plane_width = sequence_.mi_cols * 4 / (1 + sx),
        .plane_height = sequence_.mi_rows * 4 / (1 + sy),
        .chroma = plane != 0,
        .above = block.mi_row > tile_.row_begin,
        .left = block.mi_col > tile_.col_begin,
    };
}

// A settled vector may put the reference template outside the frame.
bool SuperblockSearch::can_weight(PartitionBlock const& block, InterChoice const& choice) const {
    if (choice.refs[0] == tip_frame
        || (choice.mode != PredictionMode::NearMv && choice.mode != PredictionMode::NewMv)
        || std::min(block_width(block.size), block_height(block.size)) < 8) {
        return false;
    }
    auto const& ref = picture_.references[static_cast<uint8_t>(choice.refs[0])]->reconstruction();
    for (int plane = 0; plane < planes_; ++plane) {
        auto const area = illumination_block(block, choice.mv[0], plane);
        if ((!area.above && !area.left)
            || !bawp_args_valid(
                std::as_const(*picture_.reconstruction).coded_plane(plane),
                ref.coded_plane(plane),
                area,
                plane == 0 ? BawpAlpha::Derived : BawpAlpha::Chroma,
                256
            )) {
            return false;
        }
    }
    return true;
}

void SuperblockSearch::add_bawp_candidates(PartitionBlock const& block) {
    auto& candidates = buffers_.inter_candidates;
    size_t const count = candidates.size();
    int tried = 0;
    for (size_t i = 0; i < count && tried < 2; ++i) {
        auto candidate = candidates[i];
        if (!can_weight(block, candidate.choice)) {
            continue;
        }
        ++tried;
        candidate.tool = InterTool::Bawp;
        for (auto const mode : {BawpChoice::Derived, BawpChoice::Darker, BawpChoice::Brighter}) {
            candidate.choice.bawp = mode;
            candidate.score = inter_prediction_cost(block, candidate);
            candidates.push_back(candidate);
        }
    }
}

} // namespace decision
} // namespace nyav2
