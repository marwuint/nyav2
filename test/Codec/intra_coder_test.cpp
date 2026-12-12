#include "Codec/block_walk.hpp"
#include "Codec/intra_coder.hpp"
#include "Codec/sequence_control.hpp"
#include "Common/picture.hpp"
#include "check.hpp"

#include <algorithm>
#include <utility>
#include <vector>

namespace {

using nyav2::ChromaFormat;
using nyav2::ConstPlaneView;
using nyav2::EncoderConfig;
using nyav2::PartitionBlock;
using nyav2::PartitionPicture;
using nyav2::PartitionType;
using nyav2::Picture;
using nyav2::PlaneView;
using nyav2::Sample;
using nyav2::SequenceControl;

struct Shape {
    int width;
    int height;
    int superblock;
    ChromaFormat format;
};

// Walked with the intra partition rule, the trees of all superblocks code a legal partition at
// every node and end in blocks the coder handles (one transform block per plane, inside the
// 4x4 grid), and those blocks cover the 4x4 grid of the picture exactly once.
void partitions_cover_the_picture_with_codable_blocks() {
    for (Shape const& shape : {
             Shape{.width = 202, .height = 118, .superblock = 64, .format = ChromaFormat::Yuv420},
             Shape{.width = 202, .height = 118, .superblock = 128, .format = ChromaFormat::Yuv420},
             Shape{.width = 176, .height = 144, .superblock = 256, .format = ChromaFormat::Yuv420},
             Shape{.width = 200, .height = 120, .superblock = 128, .format = ChromaFormat::Yuv444},
             Shape{.width = 98, .height = 34, .superblock = 64, .format = ChromaFormat::Yuv422},
             Shape{.width = 66, .height = 66, .superblock = 128, .format = ChromaFormat::Yuv400},
         }) {
        EncoderConfig config;
        config.width = shape.width;
        config.height = shape.height;
        config.format = shape.format;
        config.superblock_size = shape.superblock;
        // A 256x256 sequence is all intra.
        config.intra_period = 1;
        config.thread_count = 1;
        auto const sequence = SequenceControl::create(config);
        CHECK(sequence.has_value());
        if (!sequence) {
            continue;
        }
        PartitionPicture const picture = nyav2::partition_picture(*sequence);
        std::vector<int> covered(static_cast<size_t>(picture.mi_rows * picture.mi_cols));
        int illegal = 0;
        int uncodable = 0;
        auto choose = [&](PartitionBlock const& block) {
            PartitionType const partition = nyav2::choose_intra_partition(picture, block);
            illegal += nyav2::is_codable({
                           .picture = picture,
                           .block = block,
                           .neighbours = {},
                           .partition = partition,
                       })
                           ? 0
                           : 1;
            return partition;
        };
        auto leaf = [&](PartitionBlock const& block) {
            if (!nyav2::is_coded_block(picture, block)) {
                ++uncodable;
                return;
            }
            for (int r = 0; r < nyav2::block_height_mi(block.size); ++r) {
                for (int c = 0; c < nyav2::block_width_mi(block.size); ++c) {
                    int const index = ((block.mi_row + r) * picture.mi_cols) + block.mi_col + c;
                    ++covered[static_cast<size_t>(index)];
                }
            }
        };
        for (int sb_row = 0; sb_row < sequence->sb_rows; ++sb_row) {
            for (int sb_col = 0; sb_col < sequence->sb_cols; ++sb_col) {
                nyav2::walk_partition(
                    picture,
                    nyav2::superblock_root(*sequence, sb_row, sb_col),
                    choose,
                    leaf
                );
            }
        }
        CHECK(illegal == 0);
        CHECK(uncodable == 0);
        CHECK(std::ranges::all_of(covered, [](int count) {
            return count == 1;
        }));
    }
}

// A 17x9 4:2:0 picture is coded at 24x16 luma and 12x8 chroma. Once filled, every coded sample
// beyond the visible area repeats the nearest visible one.
void fills_the_coded_area_from_the_visible_edge() {
    auto created = Picture::create(17, 9, ChromaFormat::Yuv420, 32);
    CHECK(created.has_value());
    if (!created) {
        return;
    }
    Picture& picture = *created;
    for (int plane = 0; plane < picture.plane_count(); ++plane) {
        PlaneView const visible = picture.plane(plane);
        for (int y = 0; y < visible.height; ++y) {
            for (int x = 0; x < visible.width; ++x) {
                visible.row(y)[static_cast<size_t>(x)] = static_cast<Sample>(1 + x + (32 * y));
            }
        }
    }
    nyav2::fill_coded_area(picture);
    int wrong = 0;
    for (int plane = 0; plane < picture.plane_count(); ++plane) {
        ConstPlaneView const visible = std::as_const(picture).plane(plane);
        ConstPlaneView const coded = std::as_const(picture).coded_plane(plane);
        CHECK(coded.width > visible.width);
        CHECK(coded.height > visible.height);
        for (int y = 0; y < coded.height; ++y) {
            for (int x = 0; x < coded.width; ++x) {
                int const nearest_x = std::min(x, visible.width - 1);
                int const nearest_y = std::min(y, visible.height - 1);
                auto const expected = static_cast<Sample>(1 + nearest_x + (32 * nearest_y));
                wrong += coded.row(y)[static_cast<size_t>(x)] == expected ? 0 : 1;
            }
        }
    }
    CHECK(wrong == 0);
}

void large_transform_order() {
    PartitionPicture picture{.mi_rows = 32, .mi_cols = 32, .ss_x = 1, .ss_y = 1};
    PartitionBlock block{.size = nyav2::BlockSize::Block128x128, .chroma = {}};
    std::vector<int> planes;
    auto const visit = [&](nyav2::TxBlockPlace const& place) {
        planes.push_back(place.plane);
        CHECK(place.size == nyav2::TxSize::Tx64x64);
        if (place.plane == 0) {
            CHECK(place.x == (place.index % 2) * 64);
            CHECK(place.y == (place.index / 2) * 64);
        }
    };
    nyav2::for_each_tx_block(picture, block, nyav2::TxPartition::None, visit);
    CHECK((planes == std::vector<int>{0, 1, 2, 0, 0, 0}));
    picture.ss_y = 0;
    planes.clear();
    nyav2::for_each_tx_block(picture, block, nyav2::TxPartition::None, visit);
    CHECK((planes == std::vector<int>{0, 1, 2, 0, 0, 1, 2, 0}));
    block.size = nyav2::BlockSize::Block64x128;
    CHECK(!nyav2::is_coded_block(picture, block));
}

} // namespace

int main() {
    large_transform_order();
    partitions_cover_the_picture_with_codable_blocks();
    fills_the_coded_area_from_the_visible_edge();
    return check_result();
}
