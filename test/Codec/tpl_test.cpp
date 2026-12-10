#include "Codec/motion_estimation.hpp"
#include "Codec/picture_control.hpp"
#include "Codec/sequence_control.hpp"
#include "Codec/tpl.hpp"
#include "Common/picture.hpp"
#include "Quant/quantizer.hpp"
#include "check.hpp"

#include <cstdint>
#include <cstdlib>
#include <span>
#include <utility>
#include <vector>

// The hashes and sample positions here shift non-negative values.
// NOLINTBEGIN(bugprone-signed-bitwise)

// What the analysis of the temporal dependency model finds: motion between source pictures.
namespace {

using namespace nyav2;

void the_analysis_finds_motion_between_sources() {
    EncoderConfig config;
    config.width = 256;
    config.height = 128;
    config.thread_count = 1;
    auto const sequence = SequenceControl::create(config);
    CHECK(sequence.has_value());
    if (!sequence) {
        return;
    }
    auto const make = [&](int dx, int dy, int64_t display_order) {
        auto source =
            Picture::create(sequence->width, sequence->height, sequence->format, sequence->border);
        CHECK(source.has_value());
        PlaneView const luma = source->coded_plane(0);
        for (int y = 0; y < luma.height; ++y) {
            for (int x = 0; x < luma.width; ++x) {
                // A hash of the position the sample shows, smoothed a little.
                auto const u = static_cast<uint32_t>(x - dx);
                auto const v = static_cast<uint32_t>(y - dy);
                uint32_t hash = ((u / 2) * 2654435761U) ^ ((v / 2) * 0x85EBCA6BU);
                hash ^= hash >> 15;
                hash *= 0xC2B2AE35U;
                hash ^= hash >> 13;
                luma.row(y)[static_cast<size_t>(x)] =
                    static_cast<Sample>(64 + ((hash >> 12) & 127));
            }
        }
        PictureControl picture(*sequence, std::move(*source), 0);
        picture.display_order = display_order;
        extend_borders(picture.source);
        picture.source_pyramid.build(
            std::as_const(picture.source).coded_plane(0),
            motion_kernels(*sequence->kernels)
        );
        return picture;
    };
    PictureControl const reference = make(0, 0, 0);
    PictureControl moved = make(8, 4, 1);
    moved.lookahead_sources.push_back({.display_order = 0, .picture = &reference});
    moved.tpl.references.push_back(0);
    SuperblockMotion motion;
    for (int strip = 0; strip < tpl_strip_count(*sequence); ++strip) {
        analyse_tpl_strip(*sequence, moved, strip, motion);
    }
    int inside = 0;
    int found = 0;
    for (int row = 1; row + 1 < moved.tpl.rows; ++row) {
        for (int col = 1; col + 1 < moved.tpl.cols; ++col) {
            TplBlock const& block =
                moved.tpl.blocks
                    [(static_cast<size_t>(row) * static_cast<size_t>(moved.tpl.cols))
                     + static_cast<size_t>(col)];
            ++inside;
            if (block.reference == 0 && block.mv == FullpelMv{.row = -4, .col = -8}
                && block.inter_cost * 4 < block.intra_cost) {
                ++found;
            }
        }
    }
    CHECK(found == inside);
}

} // namespace

int main() {
    the_analysis_finds_motion_between_sources();
    return check_result();
}

// NOLINTEND(bugprone-signed-bitwise)
