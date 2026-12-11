#pragma once

#include "Codec/block_walk.hpp"
#include "Codec/motion_estimation.hpp"
#include "Codec/picture_control.hpp"
#include "Codec/sequence_control.hpp"
#include "Common/block_size.hpp"
#include "Entropy/inter_mode_writer.hpp"
#include "Globals/contracts.hpp"
#include "Inter/mv_prediction.hpp"

#include <array>
#include <bit>

// The frame values of an inter frame that its blocks read: the block syntax's (AV2 spec 5.18.2,
// 7.8) and motion vector prediction's (7.12), derived from the headers the stream carries, and
// the find mode context process (7.11.2) that reads the decoded neighbours.

namespace nyav2 {

// The values of `picture`'s headers (`make_frame_header` with its frame setup), and the
// projected motion field (7.9) in `field`, worked out in `scratch`.
[[nodiscard]] InterFrame make_inter_frame(
    SequenceControl const& sequence,
    PictureControl const& picture,
    MotionFieldScratch& scratch,
    MotionField& field
) NY_PRE(!picture.is_intra());

// skip_mode_frames (5.20.7.10): the references of a skip mode block, from its decoded
// neighbours in NPosBuf, else the frame's SkipModeFrame. The encoder enables no TIP, so no
// neighbour predicts from TIP_FRAME.
[[nodiscard]] std::array<int, 2> skip_mode_refs(
    InterNeighbours const& npos_buf,
    std::array<int, 2> skip_mode_frame
);

// 7.11.2 find_mode_ctx: NewMvContext of `block` (single prediction when `ref_frame[1]` is None),
// from the decoded blocks `grid` holds. WarpMvCount and WarpSampleFound are not derived: the
// encoder codes no warp syntax.
[[nodiscard]] int new_mv_context(
    MvPredBlock const& block,
    MvPredFrame const& frame,
    MvRefGrid const& grid
) NY_PRE(mv_pred_block_valid(block, frame) && mv_ref_grid_valid(grid));

// The tile bounds as motion vector prediction takes them.
[[nodiscard]] constexpr MiTile mi_tile(TileMiBounds const& tile) {
    return {
        .row_start = tile.row_begin,
        .row_end = tile.row_end,
        .col_start = tile.col_begin,
        .col_end = tile.col_end,
    };
}

// What decode_block stores of a decoded block and the syntax of the blocks after it reads
// (5.20.4.1): its references, its flags, for an intra block FrameMvPrecision, and the filter
// of a frame that signals one (`frame_filter`), which a skip mode block replaces.
[[nodiscard]] InterNeighbour inter_neighbour(
    std::array<RefFrame, 2> ref_frame,
    bool is_inter,
    bool skip_mode,
    bool skip,
    bool masked_compound,
    MvPrecision frame_precision,
    MvRefBlock const& motion,
    InterpFilter frame_filter
);

// The interpolation filter of an inter picture whose references are reconstructed (AV2 spec
// 5.18.5.1), by the picture's `inter_frame_filter`: the filter the level names, or the one of
// EIGHTTAP and EIGHTTAP_SHARP with the least motion-compensated error. The error is measured on
// the four 32x32 blocks of a sample of 64x64 areas: motion estimation finds each block's vector
// in the nearest reference, and a sub-sample search with each filter refines it and gives that
// filter's SAD. A tie keeps EIGHTTAP. `motion` is scratch.
[[nodiscard]] InterpFilter choose_interpolation_filter(
    SequenceControl const& sequence,
    PictureControl const& picture,
    SuperblockMotion& motion
) NY_PRE(!picture.is_intra());

// NPos and NPosBuf of the block at (mi_row, mi_col) of `size` (add_neighbor, 5.20.4.1):
// `value(row, col)` gives the stored values of the decoded unit at a position inside the tile.
template<typename Value>
[[nodiscard]] std::array<InterNeighbours, 2> inter_neighbours(
    int mi_row,
    int mi_col,
    BlockSize size,
    BlockSize sb_size,
    TileMiBounds const& tile,
    Value const& value
) {
    int const bh4 = block_height_mi(size);
    int const bw4 = block_width_mi(size);
    auto const sb_log2 =
        static_cast<unsigned>(std::countr_zero(static_cast<unsigned>(block_width_mi(sb_size))));
    InterNeighbours npos;
    InterNeighbours npos_buf;
    auto const positions = std::to_array<std::array<int, 2>>({
        {mi_row + bh4 - 1, mi_col - 1},
        {mi_row - 1, mi_col + bw4 - 1},
        {mi_row, mi_col - 1},
        {mi_row - 1, mi_col},
    });
    for (auto const [row, col] : positions) {
        if (!tile.contains(row, col)) {
            continue;
        }
        // Inside the tile, so neither is negative.
        bool const above_sb_boundary =
            (static_cast<unsigned>(mi_row) >> sb_log2) != (static_cast<unsigned>(row) >> sb_log2);
        if (npos.count < 2 && !above_sb_boundary) {
            npos.entries[static_cast<size_t>(npos.count++)] = value(row, col);
        }
        if (npos_buf.count < 2) {
            npos_buf.entries[static_cast<size_t>(npos_buf.count++)] = value(row, col);
        }
    }
    return {npos, npos_buf};
}

} // namespace nyav2
