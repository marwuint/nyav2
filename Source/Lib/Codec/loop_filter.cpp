#include "Codec/loop_filter.hpp"

#include "Codec/picture_control.hpp"
#include "Common/bit_math.hpp"
#include "Common/restoration_syntax.hpp"
#include "Common/syntax_limits.hpp"
#include "Filter/ccso_frame.hpp"
#include "Filter/gdf_frame.hpp"
#include "Kernel/kernel_table.hpp"
#include "Quant/quantizer.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <inplace_vector>
#include <span>
#include <utility>

namespace nyav2 {

namespace {

[[nodiscard]] int plane_ss_x(ChromaFormat format, int plane) {
    return plane == 0 ? 0 : subsampling_x(format);
}

[[nodiscard]] int plane_ss_y(ChromaFormat format, int plane) {
    return plane == 0 ? 0 : subsampling_y(format);
}

[[nodiscard]] int coded_width(SequenceControl const& sequence) {
    return sequence.mi_cols * mi_size;
}

[[nodiscard]] int coded_height(SequenceControl const& sequence) {
    return sequence.mi_rows * mi_size;
}

// Width and height of the frame's superblocks in luma samples (SbSize).
[[nodiscard]] int superblock_samples(SequenceControl const& sequence) {
    return sequence.superblock_size_mi * mi_size;
}

// Luma rows [begin, end) of superblock row `sb_row`.
struct RowSpan {
    int begin = 0;
    int end = 0;
};

[[nodiscard]] RowSpan superblock_rows(SequenceControl const& sequence, int sb_row) {
    int const sb = superblock_samples(sequence);
    return {.begin = sb_row * sb, .end = std::min((sb_row + 1) * sb, coded_height(sequence))};
}

// Copies luma rows `rows` (and the chroma rows they cover) of every plane from `from` to `to`.
void copy_rows(Picture const& from, Picture& to, RowSpan rows) {
    for (int plane = 0; plane < from.plane_count(); ++plane) {
        int const ss_y = plane_ss_y(from.format(), plane);
        ConstPlaneView const src = from.coded_plane(plane);
        PlaneView const dst = to.coded_plane(plane);
        int const end = std::min(asr(rows.end, ss_y), src.height);
        for (int y = asr(rows.begin, ss_y); y < end; ++y) {
            std::ranges::copy(src.row(y), dst.row(y).begin());
        }
    }
}

[[nodiscard]] bool restoration_on(LoopFilterParams const& params) {
    return std::ranges::any_of(params.restoration.types, [](RestorationType type) {
        return type != RestorationType::None;
    });
}

// The filters after CDEF change CdefFrame or read it.
[[nodiscard]] bool uses_cdef_frame(LoopFilterParams const& params) {
    return params.cdef || params.ccso || params.gdf || restoration_on(params);
}

// CdefFrame differs from the deblocked reconstruction.
[[nodiscard]] bool cdef_frame_changed(LoopFilterParams const& params) {
    return params.cdef || params.ccso;
}

// --- Fixed per-unit rules ----------------------------------------------------------------------
//
// Without a search every choice is a function of the unit's position, chosen so that
// neighbouring units differ: the stream then exercises every per-unit syntax element and its
// contexts, and the filters change samples.

[[nodiscard]] int8_t cdef_unit_index(int unit_row, int unit_col, int strengths) {
    return static_cast<int8_t>((unit_row + unit_col) % strengths);
}

// The first unit of each plane is on, so a picture of one unit is filtered too.
[[nodiscard]] uint8_t ccso_unit_flag(int plane, int unit_row, int unit_col) {
    return (unit_row + (2 * unit_col) + plane) % 4 != 3 ? 1 : 0;
}

[[nodiscard]] uint8_t gdf_block_flag(int block_row, int block_col) {
    return (block_row + block_col) % 2 == 0 ? 1 : 0;
}

[[nodiscard]] CcsoPlaneSyntax ccso_syntax(CcsoPlaneParams const& params) {
    return {
        .bo_only = params.bo_only,
        .scale_idx = params.scale_idx,
        .quant_idx = params.quant_idx,
        .ext_filter = params.ext_filter,
        .edge_clf = params.edge_clf,
        .max_band_log2 = params.max_band_log2,
        .offset_idx = params.offset_idx,
    };
}

// The CCSO parameters of a plane in `mode`. Edge classification uses a different filter shape
// and quantizer per plane, and the offsets cycle through the whole Ccso_Offset table.
[[nodiscard]] CcsoPlaneParams ccso_plane_params(CcsoMode mode, int plane) {
    CcsoPlaneParams params;
    if (mode == CcsoMode::Band) {
        params.bo_only = true;
        params.scale_idx = static_cast<uint8_t>(plane);
        params.max_band_log2 = 3;
    } else {
        params.scale_idx = 1;
        params.quant_idx = static_cast<uint8_t>(1 + plane);
        params.ext_filter = static_cast<uint8_t>((2 * plane) + 1);
        // CCSO_Quant_Sz[1][quant_idx] is never 0, so ccso_edge_clf may be coded.
        params.edge_clf = plane == 1;
        params.max_band_log2 = 1;
    }
    size_t const count = ccso_coded_offset_count(ccso_syntax(params));
    for (size_t i = 0; i < count; ++i) {
        params.offset_idx[i] = static_cast<uint8_t>(
            ((i * 3) + static_cast<size_t>(plane) + 1) % ccso_offset_idx_count
        );
    }
    return params;
}

// Non-separable Wiener filter `pattern`, 0 to 4, each different, small enough to keep the
// picture recognisable. Every coefficient lies well inside Wiener_Ns_Taps_Min and
// Wiener_Ns_Taps_K.
[[nodiscard]] WienerNsFilter wiener_filter(int pattern, int plane) {
    WienerNsFilter filter{};
    int const count = plane == 0 ? wienerns_coeffs_luma : wienerns_coeffs_chroma;
    for (int j = 0; j < count; ++j) {
        filter[static_cast<size_t>(j)] = static_cast<int16_t>(((pattern + (j * 3)) % 5) - 2);
    }
    return filter;
}

// LrType and LrWienerNs of unit (row, col) of a plane of type `frame_type`.
[[nodiscard]] LrUnit restoration_unit(RestorationType frame_type, int plane, int row, int col) {
    int const k = (row * 3) + col;
    LrUnit unit;
    switch (frame_type) {
    case RestorationType::PcWiener:
        unit.type = k % 4 == 3 ? RestorationType::None : RestorationType::PcWiener;
        break;
    case RestorationType::WienerNonsep:
        unit.type = k % 3 == 2 ? RestorationType::None : RestorationType::WienerNonsep;
        break;
    case RestorationType::Switchable: {
        constexpr std::array<RestorationType, 3> cycle{
            RestorationType::WienerNonsep,
            RestorationType::PcWiener,
            RestorationType::None,
        };
        unit.type = cycle[static_cast<size_t>(k % 3)];
        break;
    }
    case RestorationType::None:
        break;
    }
    if (unit.type == RestorationType::WienerNonsep) {
        unit.filter = wiener_filter(k % 5, plane);
    }
    return unit;
}

// lr_unit_shift and lr_uv_shift (5.18.7.11): the smallest units the frame's superblock size
// can signal, and chroma units no smaller than 64 >> SubsamplingY.
struct RestorationShifts {
    uint8_t luma = 3;
    uint8_t chroma = 3;
};

[[nodiscard]] RestorationShifts restoration_shifts(SequenceControl const& sequence) {
    // AV2 spec 5.18.7.11. A 256x256 superblock has only use_half_size.
    int const sb_log2 = std::countr_zero(static_cast<unsigned>(superblock_samples(sequence)));
    auto const max_shift = static_cast<uint8_t>(9 - sb_log2);
    int const max_ss = std::max(subsampling_x(sequence.format), subsampling_y(sequence.format));
    int const min_chroma = asr(64, subsampling_y(sequence.format));
    uint8_t chroma = max_shift;
    while (asr(asr(restoration_tilesize_max, max_ss), chroma) < min_chroma) {
        --chroma;
    }
    return {.luma = max_shift, .chroma = chroma};
}

void choose_restoration(
    SequenceControl const& sequence,
    LoopFilterState const& state,
    int qindex,
    LoopFilterParams& params
) {
    RestorationShifts const shifts = restoration_shifts(sequence);
    int const max_ss = std::max(subsampling_x(sequence.format), subsampling_y(sequence.format));
    LrFrameParams& lr = params.restoration_units;
    lr.num_filter_classes = 1;
    lr.base_q_idx = qindex;
    lr.ac_qstep = ac_quant(qindex, 0, 0, sequence.bit_depth);
    lr.depth = sequence.bit_depth;
    lr.cfl_ds_filter_index = 0;
    lr.disable_loopfilters_across_tiles = sequence.filters.independent_tiles;
    lr.tile_mi_row_starts = state.tiles.mi_row_edges;
    lr.tile_mi_col_starts = state.tiles.mi_col_edges;
    for (int plane = 0; plane < 3; ++plane) {
        auto const p = static_cast<size_t>(plane);
        RestorationType const type = plane < plane_count(sequence.format)
                                         ? sequence.filters.restoration_types[p]
                                         : RestorationType::None;
        params.restoration.types[p] = type;
        LrPlaneParams& plane_params = lr.planes[p];
        plane_params.frame_type = type;
        plane_params.frame_filters_on = false;
        plane_params.unit_size = plane == 0
                                     ? asr(restoration_tilesize_max, shifts.luma)
                                     : asr(asr(restoration_tilesize_max, max_ss), shifts.chroma);
    }
    bool const luma = params.restoration.types[0] != RestorationType::None;
    bool const chroma = params.restoration.types[1] != RestorationType::None
                        || params.restoration.types[2] != RestorationType::None;
    params.restoration.luma_unit_shift = luma ? shifts.luma : 3;
    params.restoration.chroma_unit_shift = chroma ? shifts.chroma : 3;
    init_lr_units(lr, sequence.format);
    for (int plane = 0; plane < 3; ++plane) {
        LrPlaneParams& plane_params = lr.planes[static_cast<size_t>(plane)];
        for (int row = 0; row < plane_params.unit_rows; ++row) {
            for (int col = 0; col < plane_params.unit_cols; ++col) {
                plane_params.unit(row, col) =
                    restoration_unit(plane_params.frame_type, plane, row, col);
            }
        }
    }
}

// --- Saved deblocked rows ----------------------------------------------------------------------

// The rows GDF reads beside each stripe (`GdfPicture::above` and `below`) that lie in luma rows
// `rows` of `deblocked`. Stripes as in `Filter/gdf_frame`: counted over the tile rows from the
// top, stripe k of a tile row [top, bottom) spans [top + 64k - 8, top + 64k + 56), cut to the
// tile with disable_loopfilters_across_tiles and to the picture without it.
void save_gdf_rows(
    SequenceControl const& sequence,
    LoopFilterState& state,
    ConstPlaneView deblocked,
    RowSpan rows
) {
    std::vector<int> const& edges = state.tiles.luma_row_edges;
    int const height = coded_height(sequence);
    bool const independent = sequence.filters.independent_tiles;
    auto const copy = [&](std::vector<Sample>& to, int slot, int y) {
        if (y < rows.begin || y >= rows.end) {
            return;
        }
        std::ranges::copy(deblocked.row(y), to.begin() + (ptrdiff_t{slot} * deblocked.width));
    };
    int stripe = 0;
    for (size_t tile_row = 0; tile_row + 1 < edges.size(); ++tile_row) {
        int const top = edges[tile_row];
        int const bottom = edges[tile_row + 1];
        int const limit_top = independent ? top : 0;
        int const limit_bottom = independent ? bottom : height;
        for (int k = 0; k < gdf_stripes_in_tile(bottom - top); ++k, ++stripe) {
            int const unclipped = top + (k * gdf_stripe_height) - gdf_stripe_offset;
            int const first = std::max(limit_top, unclipped);
            int const last = std::min(limit_bottom, unclipped + gdf_stripe_height) - 1;
            for (int i = 0; i < gdf_boundary_rows; ++i) {
                int const slot = (stripe * gdf_boundary_rows) + i;
                if (first - gdf_boundary_rows + i >= limit_top) {
                    copy(state.gdf_above, slot, first - gdf_boundary_rows + i);
                }
                if (last + 1 + i < limit_bottom) {
                    copy(state.gdf_below, slot, last + 1 + i);
                }
            }
        }
    }
}

// --- Filter inputs -----------------------------------------------------------------------------

[[nodiscard]] DeblockFrameParams deblock_params(
    SequenceControl const& sequence,
    LoopFilterState const& state
) {
    DeblockingParams const& df = state.params.deblocking;
    DeblockFrameParams params;
    params.mi_rows = sequence.mi_rows;
    params.mi_cols = sequence.mi_cols;
    params.sb_size = sequence.superblock_size;
    params.depth = sequence.bit_depth;
    params.plane_count = plane_count(sequence.format);
    params.ss_x = subsampling_x(sequence.format);
    params.ss_y = subsampling_y(sequence.format);
    params.apply = df.apply;
    params.kernels = deblock_kernels(*sequence.kernels);
    std::ranges::transform(df.delta_q, params.delta_q.begin(), [](int8_t delta) -> int {
        return delta;
    });
    // The frame codes no chroma AC delta and the sequence no base delta.
    params.chroma_ac_delta = {0, 0};
    // No prediction subblocks. A separate chroma tree has no skip flags.
    params.sub_pu_edges = false;
    params.intra_sdp = state.intra_sdp;
    params.tiles_independent = sequence.filters.independent_tiles;
    params.tile_col_starts = state.tiles.mi_col_starts16;
    params.tile_row_starts = state.tiles.mi_row_starts16;
    return params;
}

[[nodiscard]] CdefFrameParams cdef_params(
    SequenceControl const& sequence,
    LoopFilterTiles const& tiles,
    CdefParams const& cdef
) {
    CdefFrameParams params;
    params.depth = sequence.bit_depth;
    params.num_planes = plane_count(sequence.format);
    params.sub_x = subsampling_x(sequence.format);
    params.sub_y = subsampling_y(sequence.format);
    params.mi_rows = sequence.mi_rows;
    params.mi_cols = sequence.mi_cols;
    params.damping = cdef.damping;
    params.on_skip_txfm = cdef.on_skip_txfm;
    params.strength_count = cdef.strength_count;
    for (size_t i = 0; i < cdef.strength_count; ++i) {
        params.strengths[i] = {
            .y_pri = cdef.luma[i].primary,
            .y_sec = cdef.luma[i].secondary,
            .uv_pri = cdef.chroma[i].primary,
            .uv_sec = cdef.chroma[i].secondary,
        };
    }
    if (sequence.filters.independent_tiles) {
        params.tile_mi_row_starts = tiles.mi_row_starts;
        params.tile_mi_col_starts = tiles.mi_col_starts;
    }
    return params;
}

[[nodiscard]] std::vector<int> mi_starts(std::vector<int> const& edges) {
    return {edges.begin(), edges.end() - 1};
}

[[nodiscard]] std::vector<uint16_t> narrow(std::vector<int> const& values) {
    std::vector<uint16_t> result;
    result.reserve(values.size());
    for (int const value : values) {
        result.push_back(static_cast<uint16_t>(value));
    }
    return result;
}

[[nodiscard]] std::vector<int> scaled(std::vector<int> const& values, int factor) {
    std::vector<int> result;
    result.reserve(values.size());
    for (int const value : values) {
        result.push_back(value * factor);
    }
    return result;
}

[[nodiscard]] std::vector<int> mi_edges(SequenceControl const& sequence, bool rows) {
    std::vector<int> edges;
    int const sb = sequence.superblock_size_mi;
    for (TileRect const& tile : sequence.tiles) {
        if (rows && tile.sb_col_begin == 0) {
            edges.push_back(tile.sb_row_begin * sb);
        }
        if (!rows && tile.sb_row_begin == 0) {
            edges.push_back(tile.sb_col_begin * sb);
        }
    }
    edges.push_back(rows ? sequence.mi_rows : sequence.mi_cols);
    return edges;
}

[[nodiscard]] int gdf_stripe_total(LoopFilterTiles const& tiles) {
    return gdf_stripe_count(
        {.col_starts = tiles.luma_col_edges, .row_starts = tiles.luma_row_edges}
    );
}

} // namespace

LoopFilterTiles::LoopFilterTiles(SequenceControl const& sequence)
    : mi_row_edges(mi_edges(sequence, true))
    , mi_col_edges(mi_edges(sequence, false))
    , mi_row_starts16(narrow(mi_starts(mi_row_edges)))
    , mi_col_starts16(narrow(mi_starts(mi_col_edges)))
    , luma_row_edges(scaled(mi_row_edges, mi_size))
    , luma_col_edges(scaled(mi_col_edges, mi_size)) {
    mi_row_starts = mi_starts(mi_row_edges);
    mi_col_starts = mi_starts(mi_col_edges);
}

LoopFilterFacts::LoopFilterFacts(SequenceControl const& sequence)
    : deblock_units(area(sequence.mi_rows, sequence.mi_cols))
    , cdef_units(area(sequence.mi_rows, sequence.mi_cols))
    , tx_skip(area(sequence.mi_rows, sequence.mi_cols)) {
    for (int plane = 0; plane < plane_count(sequence.format); ++plane) {
        deblock_tx[static_cast<size_t>(plane)].resize(area(
            asr(sequence.mi_rows, plane_ss_y(sequence.format, plane)),
            asr(sequence.mi_cols, plane_ss_x(sequence.format, plane))
        ));
    }
}

void LoopFilterFacts::reset() {
    std::ranges::fill(deblock_units, DeblockUnit{});
    std::ranges::fill(cdef_units, CdefMiFacts{});
    std::ranges::fill(tx_skip, uint8_t{0});
    for (std::vector<DeblockTx>& plane : deblock_tx) {
        std::ranges::fill(plane, DeblockTx{});
    }
}

void LoopFilterParams::reset() {
    deblocking = {};
    gdf.reset();
    cdef.reset();
    restoration = {};
    ccso.reset();
    cdef_idx.clear();
    ccso_unit_log2 = 0;
    for (std::vector<uint8_t>& flags : ccso_blk) {
        flags.clear();
    }
    gdf_block_size = 0;
    gdf_blocks.clear();
    for (LrPlaneParams& plane : restoration_units.planes) {
        plane.frame_type = RestorationType::None;
        plane.unit_rows = 0;
        plane.unit_cols = 0;
        plane.units.clear();
    }
}

LoopFilterState::LoopFilterState(SequenceControl const& sequence, Picture cdef_frame_in)
    : tiles(sequence)
    , facts(sequence)
    , cdef_frame(std::move(cdef_frame_in))
    , lr_boundaries(sequence.format, coded_width(sequence), coded_height(sequence))
    , gdf_stripes(gdf_stripe_total(tiles)) {
    size_t const boundary = area(gdf_stripes * gdf_boundary_rows, coded_width(sequence));
    gdf_above.resize(boundary);
    gdf_below.resize(boundary);
    if (sequence.filters.ccso) {
        auto const samples = [](SequenceControl const& grid) {
            int const log2 = std::countr_zero(static_cast<unsigned>(superblock_samples(grid)));
            return static_cast<size_t>(grid.sb_rows) * ccso_scratch_size(log2);
        };
        ccso_scratch.resize(std::max(samples(sequence), samples(sequence.for_frame(false))));
    }
}

void LoopFilterState::recycle() {
    facts.reset();
    params.reset();
}

int deblocking_par_bits(LoopFilterConfig const& config) {
    int bits = 2;
    for (int const delta : config.deblocking_delta_q) {
        while (delta < -pow2(bits - 1) || delta >= pow2(bits - 1)) {
            ++bits;
        }
    }
    return bits;
}

void choose_loop_filters(SequenceControl const& sequence, PictureControl& picture) {
    LoopFilterState& state = picture.coding->filters;
    LoopFilterParams& params = state.params;
    LoopFilterConfig const& config = sequence.filters;
    state.intra_sdp = sequence.sdp != 0 && picture.is_intra();
    params.reset();
    int const planes = plane_count(sequence.format);
    int const width = coded_width(sequence);
    int const height = coded_height(sequence);

    // deblocking_filter_params (5.18.5.2): every edge kind on, with the configured DfDeltaQ.
    if (config.deblocking) {
        params.deblocking.apply = {true, true, planes > 1, planes > 1};
        for (size_t i = 0; i < 4; ++i) {
            params.deblocking.delta_q[i] =
                static_cast<int8_t>(params.deblocking.apply[i] ? config.deblocking_delta_q[i] : 0);
        }
    }

    // gdf_params (5.18.7.9). gdf_per_block is coded only when the frame holds more than one GDF
    // block; GdfBlks alternate in a checkerboard.
    if (config.gdf) {
        GdfTileGrid const grid{
            .col_starts = state.tiles.luma_col_edges,
            .row_starts = state.tiles.luma_row_edges,
        };
        params.gdf_block_size = gdf_block_size(superblock_samples(sequence), false, grid);
        bool const per_block_coded = width > params.gdf_block_size || height > params.gdf_block_size
                                     || (config.independent_tiles && sequence.tiles.size() > 1);
        params.gdf = GdfParams{
            .per_block = config.gdf_per_block && per_block_coded,
            .pic_qc_idx = static_cast<uint8_t>(config.gdf_qc),
            .pic_scale_idx = static_cast<uint8_t>(config.gdf_scale),
        };
        int const rows = gdf_blocks_across(height, params.gdf_block_size);
        int const cols = gdf_blocks_across(width, params.gdf_block_size);
        params.gdf_blocks.resize(area(rows, cols));
        for (int row = 0; row < rows; ++row) {
            for (int col = 0; col < cols; ++col) {
                params.gdf_blocks[area(row, cols) + static_cast<size_t>(col)] =
                    gdf_block_flag(row, col);
            }
        }
    }

    // cdef_params (5.18.7.10). Every block of an intra frame codes skip_flag 0, so every 64x64
    // unit codes a cdef_idx; the units cycle through the strengths.
    if (config.cdef) {
        CdefParams cdef;
        cdef.damping = static_cast<uint8_t>(config.cdef_damping);
        cdef.strength_count = static_cast<uint8_t>(config.cdef_strengths.size());
        // The sequence header sets CdefOnSkipTxfm to always on.
        cdef.on_skip_txfm = true;
        for (size_t i = 0; i < config.cdef_strengths.size(); ++i) {
            CdefStrengths const& s = config.cdef_strengths[i];
            cdef.luma[i] = {
                .primary = static_cast<uint8_t>(s.y_pri),
                .secondary = static_cast<uint8_t>(s.y_sec),
            };
            if (planes > 1) {
                cdef.chroma[i] = {
                    .primary = static_cast<uint8_t>(s.uv_pri),
                    .secondary = static_cast<uint8_t>(s.uv_sec),
                };
            }
        }
        params.cdef = cdef;
        int const rows = cdef_unit_rows(sequence.mi_rows);
        int const cols = cdef_unit_cols(sequence.mi_cols);
        params.cdef_idx.resize(area(rows, cols));
        for (int row = 0; row < rows; ++row) {
            for (int col = 0; col < cols; ++col) {
                params.cdef_idx[area(row, cols) + static_cast<size_t>(col)] =
                    cdef_unit_index(row, col, cdef.strength_count);
            }
        }
    }

    // lr_params (5.18.7.11).
    if (config.restoration) {
        choose_restoration(sequence, state, picture.qindex, params);
    }

    // ccso_params (5.18.7.12).
    if (config.ccso) {
        int const sb_log2 = std::countr_zero(static_cast<unsigned>(superblock_samples(sequence)));
        params.ccso_unit_log2 =
            ccso_luma_size_log2(sb_log2, false, state.tiles.mi_col_edges, state.tiles.mi_row_edges);
        int const unit = pow2(params.ccso_unit_log2);
        int const rows = (height + unit - 1) / unit;
        int const cols = (width + unit - 1) / unit;
        CcsoParams ccso;
        for (int plane = 0; plane < planes; ++plane) {
            auto const p = static_cast<size_t>(plane);
            if (config.ccso_modes[p] == CcsoMode::Off) {
                continue;
            }
            ccso.planes[p] = ccso_plane_params(config.ccso_modes[p], plane);
            params.ccso_blk[p].resize(area(rows, cols));
            for (int row = 0; row < rows; ++row) {
                for (int col = 0; col < cols; ++col) {
                    params.ccso_blk[p][area(row, cols) + static_cast<size_t>(col)] =
                        ccso_unit_flag(plane, row, col);
                }
            }
        }
        params.ccso = ccso;
    }
}

void record_filter_block(
    SequenceControl const& sequence,
    LoopFilterFacts& facts,
    BlockRect const& rect,
    int qindex,
    bool skip
) {
    int const mi_row = rect.mi_row;
    int const mi_col = rect.mi_col;
    BlockSize const size = rect.size;
    // decode_block stores the shared tree's block in MiSizes[0] and, at ChromaMiRow and
    // ChromaMiCol over ChromaMiSize, in MiSizes[1]; for these blocks both are the block.
    DeblockBlock const block{
        .size = size,
        .mi_row = static_cast<uint16_t>(mi_row),
        .mi_col = static_cast<uint16_t>(mi_col),
        .sub_pu_row = static_cast<uint16_t>(mi_row),
        .sub_pu_col = static_cast<uint16_t>(mi_col),
        .sub_pu_size = max_rect_tx_size(size),
        .qindex = static_cast<uint16_t>(qindex),
        .lossless = false,
    };
    int const row_end = std::min(mi_row + block_height_mi(size), sequence.mi_rows);
    int const col_end = std::min(mi_col + block_width_mi(size), sequence.mi_cols);
    for (int r = mi_row; r < row_end; ++r) {
        for (int c = mi_col; c < col_end; ++c) {
            size_t const index = area(r, sequence.mi_cols) + static_cast<size_t>(c);
            // decode_tile sets RegionType to MIXED_REGION for every superblock.
            facts.deblock_units[index] = {
                .trees = {block, block},
                .skip = skip,
                .intra_region = false,
            };
            facts.cdef_units[index] = {
                .skip_txfm = skip,
                .lossless_luma = false,
                .lossless_chroma = false,
            };
        }
    }
}

void record_filter_tx(
    SequenceControl const& sequence,
    LoopFilterFacts& facts,
    TxBlockPlace const& place,
    int eob
) {
    int const plane = place.plane;
    TxSize const size = place.size;
    int const x = place.x;
    int const y = place.y;
    int const ss_x = plane_ss_x(sequence.format, plane);
    int const ss_y = plane_ss_y(sequence.format, plane);
    // store_tx_info: TxRowBase and TxColBase are luma 4x4 positions.
    auto const row = static_cast<uint16_t>(shl(y, ss_y) / mi_size);
    auto const col = static_cast<uint16_t>(shl(x, ss_x) / mi_size);
    int const plane_rows = asr(sequence.mi_rows, ss_y);
    int const plane_cols = asr(sequence.mi_cols, ss_x);
    // A transform block can reach past the coded picture; the grids stop at it.
    int const rows = std::min(tx_height(size) / mi_size, plane_rows - (y / mi_size));
    int const cols = std::min(tx_width(size) / mi_size, plane_cols - (x / mi_size));
    std::vector<DeblockTx>& grid = facts.deblock_tx[static_cast<size_t>(plane)];
    for (int i = 0; i < rows; ++i) {
        for (int j = 0; j < cols; ++j) {
            grid[area((y / mi_size) + i, plane_cols) + static_cast<size_t>((x / mi_size) + j)] =
                {.size = size, .mi_row = row, .mi_col = col};
            if (plane == 0) {
                facts.tx_skip[area(row + i, sequence.mi_cols) + static_cast<size_t>(col + j)] =
                    eob == 0 ? 1 : 0;
            }
        }
    }
}

// Superblock row r of the vertical edges reads and writes its own rows. The horizontal edges of
// row r read the last 7 luma (3 chroma) rows of row r - 1 and write the last 6 (2) of them, so
// they wait for the vertical edges of rows r - 1 and r (`deblock_superblock_rows`).
void deblock_superblock_row(
    SequenceControl const& sequence,
    PictureControl& picture,
    EdgeDirection edges,
    int sb_row
) {
    LoopFilterState const& state = picture.coding->filters;
    DeblockingParams const& df = state.params.deblocking;
    if (std::ranges::none_of(df.apply, std::identity{})) {
        return;
    }
    LoopFilterFacts const& facts = state.facts;
    std::array<PlaneView, 3> planes{};
    int const count = picture.reconstruction->plane_count();
    for (int plane = 0; plane < count; ++plane) {
        planes[static_cast<size_t>(plane)] = picture.reconstruction->coded_plane(plane);
    }
    DeblockLayout const layout{
        .units = facts.deblock_units,
        .tx = {facts.deblock_tx[0], facts.deblock_tx[1], facts.deblock_tx[2]},
    };
    deblock_superblock_rows(
        deblock_params(sequence, state),
        layout,
        std::span<PlaneView const>(planes).first(static_cast<size_t>(count)),
        edges,
        sb_row,
        sb_row + 1
    );
}

// Reads the deblocked reconstruction (all of deblocking is done) and writes the rows of
// CdefFrame in the superblock row, so rows do not wait for each other. It also saves the
// deblocked rows in the superblock row that loop restoration and GDF read later, because
// loop restoration overwrites the reconstruction.
void cdef_superblock_row(SequenceControl const& sequence, PictureControl& picture, int sb_row) {
    LoopFilterState& state = picture.coding->filters;
    LoopFilterParams const& params = state.params;
    Picture const& deblocked = *picture.reconstruction;
    RowSpan const rows = superblock_rows(sequence, sb_row);
    if (restoration_on(params)) {
        state.lr_boundaries.save(deblocked, rows.begin, rows.end);
    }
    if (params.gdf) {
        save_gdf_rows(sequence, state, deblocked.coded_plane(0), rows);
    }
    if (!params.cdef) {
        if (uses_cdef_frame(params)) {
            copy_rows(deblocked, state.cdef_frame, rows);
        }
        return;
    }
    CdefFrameInput const input{
        .params = cdef_params(sequence, state.tiles, *params.cdef),
        .mi = state.facts.cdef_units,
        .unit_idx = params.cdef_idx,
    };
    CdefSource source{};
    CdefDestination destination{};
    for (int plane = 0; plane < deblocked.plane_count(); ++plane) {
        auto const p = static_cast<size_t>(plane);
        source[p] = deblocked.coded_plane(plane);
        destination[p] = state.cdef_frame.coded_plane(plane);
    }
    int const units_per_row = superblock_samples(sequence) / cdef_unit_luma_size;
    int const first = sb_row * units_per_row;
    int const count = std::min(units_per_row, cdef_unit_rows(sequence.mi_rows) - first);
    cdef_filter_unit_rows(
        input,
        source,
        destination,
        first,
        count,
        cdef_kernels(*sequence.kernels)
    );
}

// Filters the rows of CdefFrame in the superblock row in place, reading the deblocked luma one
// row above and below, which nothing writes during this stage. Rows do not wait for each other.
void ccso_superblock_row(SequenceControl const& sequence, PictureControl& picture, int sb_row) {
    LoopFilterState& state = picture.coding->filters;
    LoopFilterParams const& params = state.params;
    if (!params.ccso) {
        return;
    }
    int const ss_x = subsampling_x(sequence.format);
    int const ss_y = subsampling_y(sequence.format);
    CcsoFrame frame;
    frame.kernels = ccso_kernels(*sequence.kernels);
    frame.geometry = {
        .mi_cols = sequence.mi_cols,
        .mi_rows = sequence.mi_rows,
        .sb_log2 = std::countr_zero(static_cast<unsigned>(superblock_samples(sequence))),
        .unit_log2 = params.ccso_unit_log2,
        .sub_x = ss_x,
        .sub_y = ss_y,
        .depth = sequence.bit_depth,
        .tile_col_starts = {},
        .tile_row_starts = {},
    };
    if (sequence.filters.independent_tiles) {
        frame.geometry.tile_col_starts = state.tiles.mi_col_edges;
        frame.geometry.tile_row_starts = state.tiles.mi_row_edges;
    }
    frame.luma = std::as_const(*picture.reconstruction).coded_plane(0);
    int const unit = pow2(params.ccso_unit_log2);
    int const unit_cols = (coded_width(sequence) + unit - 1) / unit;
    int const unit_rows = (coded_height(sequence) + unit - 1) / unit;
    std::array<PlaneView, 3> planes{};
    for (int plane = 0; plane < picture.reconstruction->plane_count(); ++plane) {
        auto const p = static_cast<size_t>(plane);
        planes[p] = state.cdef_frame.coded_plane(plane);
        std::optional<CcsoPlaneParams> const& plane_params = params.ccso->planes[p];
        if (!plane_params) {
            continue;
        }
        frame.planes[p] = CcsoPlane{
            .filter = ccso_plane_filter(
                ccso_syntax(*plane_params),
                sequence.bit_depth,
                plane == 0 ? 0 : ss_x,
                plane == 0 ? 0 : ss_y
            ),
            .unit_flags = {params.ccso_blk[p].data(), unit_cols, unit_cols, unit_rows},
            .lossless = std::nullopt,
        };
    }
    size_t const count = ccso_scratch_size(frame.geometry.sb_log2);
    auto const scratch =
        std::span{state.ccso_scratch}.subspan(static_cast<size_t>(sb_row) * count, count);
    ccso_filter_rows(frame, planes, sb_row, sb_row + 1, scratch);
}

// Writes the reconstruction (LrFrame) from CdefFrame for luma rows [Y0 - 8, Y1 - 8) of the
// superblock row (`loop_restore_sb_rows`). It reads CdefFrame of the same rows and the saved
// deblocked rows only, so rows do not wait for each other.
void restore_superblock_row(SequenceControl const& sequence, PictureControl& picture, int sb_row) {
    LoopFilterState& state = picture.coding->filters;
    LoopFilterParams const& params = state.params;
    if (!restoration_on(params)) {
        if (cdef_frame_changed(params)) {
            copy_rows(state.cdef_frame, *picture.reconstruction, superblock_rows(sequence, sb_row));
        }
        return;
    }
    LrBlockInfo const blocks{
        .tx_skip =
            {state.facts.tx_skip.data(), sequence.mi_cols, sequence.mi_cols, sequence.mi_rows},
        .luma_lossless = {},
        .chroma_lossless = {},
    };
    loop_restore_sb_rows(
        *picture.reconstruction,
        state.cdef_frame,
        state.lr_boundaries,
        params.restoration_units,
        blocks,
        {
            .sb_size = superblock_samples(sequence),
            .begin = sb_row,
            .end = sb_row + 1,
            .kernels = restoration_kernels(*sequence.kernels),
        }
    );
}

// Filters the stripes that end in the superblock row (luma rows [Y0 - 8, Y1 - 8), see
// `gdf_row_access`) of the reconstruction in place, reading the same rows of CdefFrame and the
// saved deblocked rows. Rows do not wait for each other.
void gdf_superblock_row(SequenceControl const& sequence, PictureControl& picture, int sb_row) {
    LoopFilterState& state = picture.coding->filters;
    LoopFilterParams const& params = state.params;
    if (!params.gdf) {
        return;
    }
    GdfParams const& gdf = *params.gdf;
    // FrameDistance of the first two references that are not restricted (refDstIdx, 7.20.5).
    std::inplace_vector<int, 2> distances;
    DerivedReferences const& references = picture.frame.derived;
    for (size_t i = 0; i < std::min<size_t>(references.num_total_refs, 2); ++i) {
        int32_t const hint = references.order_hints[i];
        if (hint != restricted_order_hint) {
            distances.push_back(
                relative_dist(static_cast<int32_t>(picture.frame.order_hint), hint)
            );
        }
    }
    GdfFrameParams const frame_params{
        .depth = sequence.bit_depth,
        .per_block = gdf.per_block,
        .block_size = params.gdf_block_size,
        .qp_idx =
            gdf_qp_idx(picture.qindex, picture.is_intra(), sequence.bit_depth, gdf.pic_qc_idx),
        .ref_dst_idx = gdf_ref_dst_idx(picture.is_intra(), distances),
        .scale = gdf.pic_scale_idx + 1,
        .across_tiles_disabled = sequence.filters.independent_tiles,
        .kernels = gdf_kernels(*sequence.kernels),
    };
    int const width = coded_width(sequence);
    int const height = coded_height(sequence);
    int const boundary_rows = state.gdf_stripes * gdf_boundary_rows;
    int const block_cols = gdf_blocks_across(width, params.gdf_block_size);
    int const block_rows = gdf_blocks_across(height, params.gdf_block_size);
    GdfPicture const gdf_picture{
        .luma = picture.reconstruction->coded_plane(0),
        .cdef_luma = std::as_const(state.cdef_frame).coded_plane(0),
        .above = {state.gdf_above.data(), width, width, boundary_rows},
        .below = {state.gdf_below.data(), width, width, boundary_rows},
        .block_flags = {params.gdf_blocks.data(), block_cols, block_cols, block_rows},
        .lossless = {},
        .tiles =
            {.col_starts = state.tiles.luma_col_edges, .row_starts = state.tiles.luma_row_edges},
    };
    gdf_filter_rows(frame_params, gdf_picture, superblock_samples(sequence), sb_row, 1);
}

} // namespace nyav2
