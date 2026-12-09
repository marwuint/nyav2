#include "Codec/picture_control.hpp"

#include <algorithm>
#include <utility>

namespace nyav2 {

CodingState::CodingState(SequenceControl const& sequence, Picture cdef_frame)
    : mode_info(sequence.mi_rows, sequence.mi_cols)
    , superblocks(static_cast<size_t>(sequence.superblock_count()))
    , tiles(sequence.tiles.size())
    , filters(sequence, std::move(cdef_frame)) {
    // A superblock codes at most one coefficient per sample, and its tree has fewer nodes
    // than twice its 4x4 units.
    auto const units = static_cast<size_t>(sequence.superblock_size_mi)
                       * static_cast<size_t>(sequence.superblock_size_mi);
    size_t samples = units * 16;
    if (sequence.format != ChromaFormat::Yuv400) {
        int const shift = subsampling_x(sequence.format) + subsampling_y(sequence.format);
        samples += 2 * ((units * 16) >> static_cast<unsigned>(shift));
    }
    for (SuperblockState& superblock : superblocks) {
        superblock.partitions.reserve(2 * units);
        superblock.coefficients.reserve(samples);
    }
}

void CodingState::recycle() {
    mode_info.reset();
    for (SuperblockState& superblock : superblocks) {
        superblock.partitions.clear();
        superblock.coefficients.clear();
        superblock.digest = 0;
    }
    for (std::vector<uint8_t>& tile : tiles) {
        tile.clear();
    }
    filters.recycle();
}

PictureControl::PictureControl(SequenceControl const& sequence, Picture source_in, int slot_in)
    : slot(slot_in)
    , source(std::move(source_in))
    , sb_activity(static_cast<size_t>(sequence.superblock_count()))
    , sb_motion(static_cast<size_t>(sequence.superblock_count())) {}

void PictureControl::recycle() {
    display_order = -1;
    std::ranges::fill(sb_activity, 0);
    std::ranges::fill(sb_motion, 0);
    decode_order = -1;
    type = FrameType::Key;
    temporal_layer = 0;
    is_reference = true;
    refresh_slot = -1;
    reference_display_orders.clear();
    features = {};
    coding.reset();
    reconstruction.reset();
    reference.reset();
    references.clear();
    qindex = 0;
    quantizer = {};
    temporal_unit.clear();
    digest = 0;
}

} // namespace nyav2
