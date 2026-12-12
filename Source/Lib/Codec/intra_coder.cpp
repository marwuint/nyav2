#include "Codec/intra_coder.hpp"

#include "Quant/quantize.hpp"

#include <algorithm>
#include <array>
#include <span>
#include <utility>

namespace nyav2 {

PartitionType choose_intra_partition(PartitionPicture const& picture, PartitionBlock const& block) {
    using enum PartitionType;
    PartitionType const inferred = inferred_partition(picture, block);
    if (inferred != Invalid) {
        return inferred;
    }
    int const width = block_width(block.size);
    int const height = block_height(block.size);
    bool const inside = block.mi_row + block_height_mi(block.size) <= picture.mi_rows
                        && block.mi_col + block_width_mi(block.size) <= picture.mi_cols;
    if (inside && width <= intra_leaf_size && height <= intra_leaf_size
        && is_codable({.picture = picture, .block = block, .neighbours = {}, .partition = None})) {
        return None;
    }
    std::array<PartitionType, 3> order{Split, Horz, Vert};
    if (width > height) {
        order = {Vert, Horz, Split};
    } else if (height > width) {
        order = {Horz, Vert, Split};
    }
    PartitionSet const allowed = partition_allowed(picture, block);
    for (PartitionType const partition : order) {
        if (allowed.contains(partition)) {
            return partition;
        }
    }
    return None;
}

void prepare_intra_picture(SequenceControl const& sequence, PictureControl& picture) {
    picture.quantizer =
        build_quantizer(picture.qindex, sequence.bit_depth, sequence.decisions.offsets);
}

void fill_coded_area(Picture& picture) {
    for (int plane = 0; plane < picture.plane_count(); ++plane) {
        ConstPlaneView const visible = std::as_const(picture).plane(plane);
        PlaneView const coded = picture.coded_plane(plane);
        for (int y = 0; y < coded.height; ++y) {
            std::span<Sample> const row = coded.row(y);
            if (y >= visible.height) {
                std::ranges::copy(coded.row(visible.height - 1), row.begin());
                continue;
            }
            std::fill(
                row.begin() + visible.width,
                row.end(),
                row[static_cast<size_t>(visible.width) - 1]
            );
        }
    }
}

IntraFrameTools intra_frame_tools(SequenceControl const& sequence, bool frame_is_intra) {
    return {
        .sb_size = sequence.superblock_size,
        .bit_depth = sequence.bit_depth,
        .monochrome = sequence.format == ChromaFormat::Yuv400,
        .ss_x = subsampling_x(sequence.format),
        .ss_y = subsampling_y(sequence.format),
        .enable_mrls = sequence.intra_tools.mrls,
        .enable_cfl_intra = sequence.intra_tools.cfl,
        .enable_mhccp = sequence.intra_tools.mhccp,
        .enable_intra_dip = sequence.intra_tools.dip,
        .frame_is_intra = frame_is_intra,
    };
}

} // namespace nyav2
