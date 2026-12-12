#include "Codec/gdf_search.hpp"

#include "Codec/picture_control.hpp"
#include "Codec/rd_cost.hpp"
#include "Common/bit_math.hpp"

#include <algorithm>

namespace nyav2 {

namespace {

// AV2 spec 7.20.5. Network output takes only 256 values. A bin gives the SSE
// change for any rounded correction o as count*o*o - 2*diff*o, before clipping.
void measure_errors(
    std::array<int64_t, 4>& costs,
    ConstPlaneView source,
    ConstPlaneView restored,
    ConstResidualView error,
    BitDepth depth
) {
    struct Bin {
        int count = 0;
        int diff = 0;
    };

    std::array<Bin, 256> histogram{};
    for (int y = 0; y < error.height; ++y) {
        auto const src = source.row(y);
        auto const rec = restored.row(y);
        auto const err = error.row(y);
        for (size_t x = 0; x < err.size(); ++x) {
            auto& bin = histogram[static_cast<size_t>(128 + err[x])];
            ++bin.count;
            bin.diff += src[x] - rec[x];
        }
    }
    for (size_t i = 0; i < histogram.size(); ++i) {
        auto const& bin = histogram[i];
        if (bin.count == 0) {
            continue;
        }
        int const prediction = static_cast<int>(i) - 128;
        for (size_t s = 0; s < costs.size(); ++s) {
            int const offset =
                round_shift_signed(prediction * (static_cast<int>(s) + 1), 12 - bit_count(depth));
            costs[s] += ((int64_t{bin.count} * offset) - (int64_t{2} * bin.diff)) * offset;
        }
    }
}

[[nodiscard]] int block_columns(SequenceControl const& sequence, LoopFilterParams const& params) {
    return gdf_blocks_across(sequence.mi_cols * mi_size, params.gdf_block_size);
}

} // namespace

void prepare_gdf_search(SequenceControl const& sequence, PictureControl& picture, uint8_t level) {
    auto& state = picture.coding->filters;
    auto& search = state.gdf_search;
    search.level = level;
    if (level != 0) {
        auto& params = state.params;
        params.gdf = GdfParams{};
        search.rows.assign(area(sequence.sb_rows, block_columns(sequence, params)), {});
        search.blocks.assign(params.gdf_blocks.size(), {});
    }
}

void GdfSearch::measure(SequenceControl const& sequence, PictureControl& picture, int row) {
    auto const input = make_gdf_inputs(sequence, picture);
    auto const& params = input.params;
    ConstPlaneView const source = picture.source.coded_plane(0);
    int const cols = input.picture.block_flags.width;
    auto const observe = [&](int qc, int x, int y, ConstResidualView err) {
        size_t const index = area(row, cols) + static_cast<size_t>(x / params.block_size);
        measure_errors(
            rows[index][static_cast<size_t>(qc)],
            source.subview(x, y, err.width, err.height),
            input.picture.luma.subview(x, y, err.width, err.height),
            err,
            sequence.bit_depth
        );
    };
    gdf_analyze_row(
        input.params,
        input.picture,
        sequence.superblock_size_mi * mi_size,
        row,
        {
            .first_qc = level == 1 ? 1 : 0,
            .end_qc = level == 1 ? 3 : 4,
            .observe = observe,
        }
    );
}

void GdfSearch::decide(SequenceControl const& sequence, PictureControl& picture) {
    if (level == 0) {
        return;
    }
    auto& params = picture.coding->filters.params;
    auto const cols = static_cast<size_t>(block_columns(sequence, params));
    auto const factor =
        static_cast<size_t>(params.gdf_block_size / (sequence.superblock_size_mi * mi_size));
    for (size_t i = 0; i < rows.size(); ++i) {
        auto& block = blocks[((i / cols / factor) * cols) + (i % cols)];
        for (size_t q = 0; q < block.size(); ++q) {
            for (size_t s = 0; s < block[q].size(); ++s) {
                block[q][s] += rows[i][q][s];
            }
        }
    }
    params.gdf.reset();
    int64_t const lambda =
        std::max<int64_t>(1, picture.rdmult / (int64_t{16} * pow2(rd_dist_shift)));
    int64_t best = 0;
    for (uint8_t q = 0; q < 4; ++q) {
        for (uint8_t s = 0; s < 4; ++s) {
            int64_t frame = lambda * (blocks.size() > 1 ? 5 : 4);
            int64_t selective = frame + (lambda * static_cast<int64_t>(blocks.size()));
            for (auto const& block : blocks) {
                frame += block[q][s];
                selective += std::min<int64_t>(0, block[q][s]);
            }
            if (std::min(frame, selective) < best) {
                best = std::min(frame, selective);
                params.gdf =
                    GdfParams{.per_block = selective < frame, .pic_qc_idx = q, .pic_scale_idx = s};
                for (size_t i = 0; i < blocks.size(); ++i) {
                    params.gdf_blocks[i] = blocks[i][q][s] < 0 ? 1 : 0;
                }
            }
        }
    }
}

} // namespace nyav2
