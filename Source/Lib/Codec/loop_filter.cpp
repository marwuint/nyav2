#include "Codec/loop_filter.hpp"

#include "Codec/candidate_policy.hpp"
#include "Codec/picture_control.hpp"
#include "Codec/rd_cost.hpp"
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
#include <concepts>
#include <inplace_vector>
#include <numeric>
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
    params.chroma_ac_delta = {sequence.decisions.offsets.u_ac, sequence.decisions.offsets.v_ac};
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

[[nodiscard]] DeblockLayout deblock_layout(LoopFilterFacts const& facts) {
    return {
        .units = facts.deblock_units,
        .tx = {facts.deblock_tx[0], facts.deblock_tx[1], facts.deblock_tx[2]},
    };
}

// --- Searches ----------------------------------------------------------------------------------

// The levels of the picture's searches: 0 where the filter is off or its parameters are
// configured by hand.
[[nodiscard]] FilterSearchFeatures search_features(
    SequenceControl const& sequence,
    PictureFeatures const& features,
    PictureTraits traits
) {
    LoopFilterConfig const& config = sequence.filters;
    return {
        .deblock_level =
            config.deblocking && config.deblocking_search ? features.deblock_level : uint8_t{0},
        .cdef_level = config.cdef && config.cdef_search ? features.cdef_level : uint8_t{0},
        .is_intra = traits.is_intra,
        .temporal_layer = traits.temporal_layer,
    };
}

// The levels of the two kinds of picture a sequence has. The ladders give every inter picture
// of a preset the same level, and an override names intra or inter pictures.
[[nodiscard]] std::array<FilterSearchFeatures, 2> sequence_search_features(
    SequenceControl const& sequence
) {
    constexpr PictureTraits intra{.is_intra = true, .is_reference = true, .temporal_layer = 0};
    constexpr PictureTraits inter{.is_intra = false, .is_reference = true, .temporal_layer = 0};
    return {
        search_features(sequence, sequence.picture_features(intra), intra),
        search_features(sequence, sequence.picture_features(inter), inter),
    };
}

// DfDeltaQ of a picture without a search of its own: the offsets of the reference of its own
// temporal layer, or of the first reference, and the configured ones without either.
[[nodiscard]] std::array<int8_t, 4> deblock_start(
    SequenceControl const& sequence,
    PictureControl const& picture,
    DeblockSearchPlan const& plan
) {
    if (plan.from_reference && !picture.references.empty()) {
        FilterMemory const* chosen = &picture.references.front()->filter_memory();
        for (PoolRef<ReferenceEntry const> const& reference : picture.references) {
            if (reference->filter_memory().temporal_layer == picture.temporal_layer) {
                chosen = &reference->filter_memory();
                break;
            }
        }
        return chosen->deblocking_delta_q;
    }
    std::array<int8_t, 4> start{};
    std::ranges::transform(sequence.filters.deblocking_delta_q, start.begin(), [](int delta) {
        return static_cast<int8_t>(delta);
    });
    return start;
}

// The sampled superblock rows of a deblocking search: every `step`-th, from the middle of the
// first group so that a short picture has one.
[[nodiscard]] int deblock_sample_row(SequenceControl const& sequence, int step, int unit) {
    return std::min(step / 2, sequence.sb_rows - 1) + (unit * step);
}

[[nodiscard]] int deblock_sample_count(SequenceControl const& sequence, int step) {
    int const first = deblock_sample_row(sequence, step, 0);
    return ((sequence.sb_rows - 1 - first) / step) + 1;
}

[[nodiscard]] size_t deblock_table_index(int kind, int step) {
    return (static_cast<size_t>(kind) * deblock_search_steps)
           + static_cast<size_t>(step + deblock_search_radius);
}

void plan_deblock_search(SequenceControl const& sequence, PictureControl& picture) {
    LoopFilterState& state = picture.coding->filters;
    FilterSearchState& search = state.search;
    FilterSearchFeatures const features = search_features(
        sequence,
        picture.features,
        {.is_intra = picture.is_intra(), .temporal_layer = picture.temporal_layer}
    );
    if (features.deblock_level == 0) {
        return;
    }
    DeblockSearchPlan const plan = preset_deblock_plan(features);
    int const par_bits = deblocking_par_bits(sequence);
    int const planes = plane_count(sequence.format);
    search.deblock_start = deblock_start(sequence, picture, plan);
    DeblockingParams& params = state.params.deblocking;
    params.apply = {true, true, planes > 1, planes > 1};
    for (size_t i = 0; i < 4; ++i) {
        params.delta_q[i] = params.apply[i] ? search.deblock_start[i] : int8_t{0};
    }
    if (!plan.search) {
        return;
    }
    search.deblock_plan = plan;
    search.deblock_candidates = deblock_candidates(plan, search.deblock_start, par_bits);
    search.deblock_tables.resize(4 * deblock_search_steps);
    int const radius = plan.radius;
    for (int kind = 0; kind < (planes > 1 ? 4 : 2); ++kind) {
        for (int step = -radius; step <= radius; ++step) {
            int const offset = search.deblock_start[static_cast<size_t>(kind)] + step;
            if (deblock_offset_codable(offset, par_bits)) {
                search.deblock_tables[deblock_table_index(kind, step)] =
                    deblock_level_thresholds(offset, sequence.bit_depth);
            }
        }
    }
    search.deblock_stats.assign(
        static_cast<size_t>(sequence.sb_rows) * deblock_stats_size(search.deblock_candidates),
        0
    );
}

void plan_cdef_search(SequenceControl const& sequence, PictureControl& picture) {
    LoopFilterState& state = picture.coding->filters;
    FilterSearchState& search = state.search;
    FilterSearchFeatures const features = search_features(
        sequence,
        picture.features,
        {.is_intra = picture.is_intra(), .temporal_layer = picture.temporal_layer}
    );
    if (features.cdef_level == 0) {
        return;
    }
    CdefSearchPlan plan = preset_cdef_plan(features);
    if (!plan.search) {
        return;
    }
    if (plane_count(sequence.format) == 1) {
        plan.chroma.clear();
    }
    search.cdef_plan = plan;
    search.cdef_damping = cdef_damping_of(picture.qindex, sequence.bit_depth);
    // The search's decision makes the parameters.
    state.params.cdef.reset();
    size_t const units = area(cdef_unit_rows(sequence.mi_rows), cdef_unit_cols(sequence.mi_cols));
    state.params.cdef_idx.assign(units, int8_t{-1});
    search.cdef_stats.resize(units * cdef_unit_stats_size(plan.luma.size(), plan.chroma.size()));
    search.cdef_analysis.resize(cdef_block_count(sequence.mi_rows, sequence.mi_cols));
    search.cdef_anchor.resize(units);
    search.cdef_coded.resize(units);
}

using SseKernel = int64_t (*)(ConstPlaneView, ConstPlaneView);

// The sum of squared differences of two areas of any size.
[[nodiscard]] int64_t area_sse(SseKernel sse, ConstPlaneView a, ConstPlaneView b) {
    int64_t total = 0;
    for (int y = 0; y < a.height; y += max_distortion_side) {
        int const height = std::min(max_distortion_side, a.height - y);
        for (int x = 0; x < a.width; x += max_distortion_side) {
            int const width = std::min(max_distortion_side, a.width - x);
            total += sse(a.subview(x, y, width, height), b.subview(x, y, width, height));
        }
    }
    return total;
}

// Rows [top, bottom) of one plane held apart from the picture.
struct Strip {
    std::span<Sample> samples;
    int top = 0;
    int bottom = 0;
    int width = 0;

    [[nodiscard]] PlaneView view() const {
        return {samples.data(), width, width, bottom - top};
    }

    void load(ConstPlaneView plane) const {
        for (int y = top; y < bottom; ++y) {
            std::ranges::copy(plane.row(y), view().row(y - top).begin());
        }
    }

    void load(Strip const& other) const {
        std::ranges::copy(other.samples.first(area(width, bottom - top)), samples.begin());
    }

    // The squared error of rows [from, to) against the same rows of `plane`.
    [[nodiscard]] int64_t error(SseKernel sse, ConstPlaneView plane, int from, int to) const {
        return area_sse(
            sse,
            ConstPlaneView(view()).subview(0, from - top, width, to - from),
            plane.subview(0, from, width, to - from)
        );
    }
};

int deblock_search_units(SequenceControl const& sequence, PictureControl const& picture) {
    DeblockSearchPlan const& plan = picture.coding->filters.search.deblock_plan;
    return plan.search ? deblock_sample_count(sequence, plan.row_step) : 0;
}

// Trial-filters one sampled superblock row under every candidate and sums the squared error
// each leaves. The horizontal edges of a row change the last rows of the row above (6 of luma,
// 2 of chroma), and those of the row below change the last rows of this one, so what a row
// answers for is its own rows moved up by that many: with every row sampled the sums add up
// to the error of the deblocked picture. The trial reads the reconstruction and writes the
// worker's strips only.
void deblock_search_row(
    SequenceControl const& sequence,
    PictureControl& picture,
    FilterSearchScratch& scratch,
    int unit
) {
    LoopFilterState& state = picture.coding->filters;
    FilterSearchState& search = state.search;
    DeblockSearchPlan const& plan = search.deblock_plan;
    DeblockCandidates const& candidates = search.deblock_candidates;
    int const sb_row = deblock_sample_row(sequence, plan.row_step, unit);
    DeblockFrameParams const params = deblock_params(sequence, state);
    DeblockLayout const layout = deblock_layout(state.facts);
    SseKernel const sse = sequence.kernels->sse;
    Picture const& reconstruction = *picture.reconstruction;
    int const sb_mi = sequence.superblock_size_mi;
    int const mi_begin = sb_row * sb_mi;
    int const mi_end = std::min(mi_begin + sb_mi, sequence.mi_rows);
    bool const last = sb_row + 1 == sequence.sb_rows;
    // The vertical edges of every row the horizontal edges read, eight above their first.
    int const vertical_begin = std::max(0, mi_begin - 4);
    scratch.vertical.resize(area(coded_width(sequence), (mi_end - vertical_begin) * mi_size));
    scratch.trial.resize(scratch.vertical.size());
    size_t const max_edges = deblock_max_edges(params, 0, vertical_begin, mi_end);
    scratch.vertical_edges.resize(max_edges);
    scratch.horizontal_edges.resize(max_edges);

    size_t const stats_size = deblock_stats_size(candidates);
    std::span<int64_t> const stats =
        std::span(search.deblock_stats)
            .subspan(static_cast<size_t>(sb_row) * stats_size, stats_size);
    size_t next = 3;
    for (int plane = 0; plane < reconstruction.plane_count(); ++plane) {
        int const ss_y = plane_ss_y(sequence.format, plane);
        ConstPlaneView const decoded = reconstruction.coded_plane(plane);
        ConstPlaneView const source = std::as_const(picture.source).coded_plane(plane);
        // Luma's horizontal edges two 4x4 rows above the row still change rows it answers for.
        int const horizontal_begin = plane == 0 ? std::max(0, mi_begin - 2) : mi_begin;
        int const reach = plane == 0 ? 6 : 2;
        int const from = sb_row == 0 ? 0 : asr(mi_begin * mi_size, ss_y) - reach;
        int const to = last ? decoded.height : asr(mi_end * mi_size, ss_y) - reach;
        Strip const vertical{
            .samples = scratch.vertical,
            .top = asr(vertical_begin * mi_size, ss_y),
            .bottom = asr(mi_end * mi_size, ss_y),
            .width = decoded.width,
        };
        Strip trial = vertical;
        trial.samples = scratch.trial;
        auto const collect = [&](EdgeDirection edges, int row_begin, auto& records) {
            DeblockEdgeRange const range{
                .plane = plane,
                .edges = edges,
                .mi_row_begin = row_begin,
                .mi_row_end = mi_end,
            };
            size_t const count = deblock_collect_edges(params, layout, range, records);
            return std::span<DeblockEdgeRecord const>(records).first(count);
        };
        std::span<DeblockEdgeRecord const> const vertical_edges =
            collect(EdgeDirection::Vertical, vertical_begin, scratch.vertical_edges);
        std::span<DeblockEdgeRecord const> const horizontal_edges =
            collect(EdgeDirection::Horizontal, horizontal_begin, scratch.horizontal_edges);
        auto const filter = [&](Strip const& strip, EdgeDirection edges, int kind, int offset) {
            int const step = offset - search.deblock_start[static_cast<size_t>(kind)];
            deblock_filter_edges(
                edges == EdgeDirection::Vertical ? vertical_edges : horizontal_edges,
                {.view = strip.view(), .top = strip.top},
                edges,
                search.deblock_tables[deblock_table_index(kind, step)],
                sequence.bit_depth,
                params.kernels
            );
        };
        stats[static_cast<size_t>(plane)] = area_sse(
            sse,
            decoded.subview(0, from, decoded.width, to - from),
            source.subview(0, from, decoded.width, to - from)
        );
        if (plane == 0) {
            // The candidates are sorted by the vertical offset: one vertical pass serves all
            // that share it.
            std::optional<int8_t> filtered;
            for (std::array<int8_t, 2> const& pair : candidates.luma) {
                if (filtered != pair[0]) {
                    vertical.load(decoded);
                    filter(vertical, EdgeDirection::Vertical, 0, pair[0]);
                    filtered = pair[0];
                }
                trial.load(vertical);
                filter(trial, EdgeDirection::Horizontal, 1, pair[1]);
                stats[next++] = trial.error(sse, source, from, to);
            }
            continue;
        }
        for (int8_t const offset : candidates.chroma[static_cast<size_t>(plane - 1)]) {
            trial.load(decoded);
            filter(trial, EdgeDirection::Vertical, 1 + plane, offset);
            filter(trial, EdgeDirection::Horizontal, 1 + plane, offset);
            stats[next++] = trial.error(sse, source, from, to);
        }
    }
}

void decide_deblocking(SequenceControl const& sequence, PictureControl& picture) {
    LoopFilterState& state = picture.coding->filters;
    FilterSearchState const& search = state.search;
    if (!search.deblock_plan.search) {
        return;
    }
    DeblockSearchPlan const& plan = search.deblock_plan;
    size_t const stats_size = deblock_stats_size(search.deblock_candidates);
    std::array<int64_t, 3 + max_deblock_luma_candidates + (2 * max_deblock_chroma_candidates)>
        totals{};
    int const samples = deblock_sample_count(sequence, plan.row_step);
    for (int unit = 0; unit < samples; ++unit) {
        auto const row = static_cast<size_t>(deblock_sample_row(sequence, plan.row_step, unit));
        for (size_t i = 0; i < stats_size; ++i) {
            totals[i] += pixel_distortion(search.deblock_stats[(row * stats_size) + i]);
        }
    }
    // The errors are of the sampled rows only, so the bits weigh that much less.
    int64_t const rdmult = std::max<int64_t>(picture.rdmult * samples / sequence.sb_rows, 1);
    state.params.deblocking = choose_deblocking(
        search.deblock_candidates,
        std::span(totals).first(stats_size),
        search.deblock_start,
        rdmult,
        deblocking_par_bits(sequence),
        plane_count(sequence.format)
    );
}

[[nodiscard]] CdefSearchInput cdef_search_input(
    SequenceControl const& sequence,
    PictureControl const& picture
) {
    LoopFilterState const& state = picture.coding->filters;
    FilterSearchState const& search = state.search;
    CdefParams frame;
    frame.damping = static_cast<uint8_t>(search.cdef_damping);
    CdefSource deblocked{};
    CdefSource source{};
    for (int plane = 0; plane < picture.reconstruction->plane_count(); ++plane) {
        auto const p = static_cast<size_t>(plane);
        deblocked[p] = std::as_const(*picture.reconstruction).coded_plane(plane);
        source[p] = picture.source.coded_plane(plane);
    }
    return {
        .params = cdef_params(sequence, state.tiles, frame),
        .deblocked = deblocked,
        .source = source,
        .mi = state.facts.cdef_units,
        .luma = search.cdef_plan.luma,
        .chroma = search.cdef_plan.chroma,
        .block_step = search.cdef_plan.block_step,
    };
}

int cdef_search_units(SequenceControl const& sequence, PictureControl const& picture) {
    return picture.coding->filters.search.cdef_plan.search ? sequence.sb_rows : 0;
}

// Measures the units of one superblock row: reads the deblocked reconstruction as the filter
// does for those rows, and writes the units' sums and the direction search of their blocks.
void cdef_search_row(
    SequenceControl const& sequence,
    PictureControl& picture,
    std::monostate& /*scratch*/,
    int sb_row
) {
    LoopFilterState& state = picture.coding->filters;
    FilterSearchState& search = state.search;
    CdefSearchInput const input = cdef_search_input(sequence, picture);
    int const units_per_row = superblock_samples(sequence) / cdef_unit_luma_size;
    int const unit_cols = cdef_unit_cols(sequence.mi_cols);
    int const first = sb_row * units_per_row;
    int const end = std::min(first + units_per_row, cdef_unit_rows(sequence.mi_rows));
    size_t const stats_size = cdef_unit_stats_size(input.luma.size(), input.chroma.size());
    CdefKernels const kernels = cdef_kernels(*sequence.kernels);
    for (int row = first; row < end; ++row) {
        for (int col = 0; col < unit_cols; ++col) {
            size_t const unit = area(row, unit_cols) + static_cast<size_t>(col);
            cdef_search_unit(
                input,
                row,
                col,
                search.cdef_analysis,
                std::span(search.cdef_stats).subspan(unit * stats_size, stats_size),
                kernels
            );
        }
    }
}

// The units that share a cdef_idx and the units that code one without CDEF on skipped blocks
// (read_cdef, 5.20.10.1): a block larger than a unit gives its index to every unit it covers,
// and a skipped block codes none.
void cdef_unit_layout(SequenceControl const& sequence, LoopFilterState& state) {
    FilterSearchState& search = state.search;
    int const unit_rows = cdef_unit_rows(sequence.mi_rows);
    int const unit_cols = cdef_unit_cols(sequence.mi_cols);
    for (int row = 0; row < unit_rows; ++row) {
        for (int col = 0; col < unit_cols; ++col) {
            size_t const unit = area(row, unit_cols) + static_cast<size_t>(col);
            int const mi_row = row * cdef_unit_mi;
            int const mi_col = col * cdef_unit_mi;
            DeblockBlock const& block =
                state.facts
                    .deblock_units[area(mi_row, sequence.mi_cols) + static_cast<size_t>(mi_col)]
                    .trees[0];
            search.cdef_anchor[unit] = static_cast<uint32_t>(
                area(block.mi_row / cdef_unit_mi, unit_cols)
                + static_cast<size_t>(block.mi_col / cdef_unit_mi)
            );
            bool coded = false;
            int const row_end = std::min(mi_row + cdef_unit_mi, sequence.mi_rows);
            int const col_end = std::min(mi_col + cdef_unit_mi, sequence.mi_cols);
            for (int r = mi_row; r < row_end && !coded; ++r) {
                std::span<CdefMiFacts const> const facts =
                    std::span(state.facts.cdef_units)
                        .subspan(
                            area(r, sequence.mi_cols) + static_cast<size_t>(mi_col),
                            static_cast<size_t>(col_end - mi_col)
                        );
                coded = std::ranges::any_of(facts, [](CdefMiFacts const& mi) {
                    return !mi.skip_txfm;
                });
            }
            search.cdef_coded[unit] = coded ? 1 : 0;
        }
    }
}

void decide_cdef(SequenceControl const& sequence, PictureControl& picture) {
    LoopFilterState& state = picture.coding->filters;
    FilterSearchState& search = state.search;
    if (!search.cdef_plan.search) {
        return;
    }
    CdefSearchPlan const& plan = search.cdef_plan;
    cdef_unit_layout(sequence, state);
    CdefDecisionInput const input{
        .layout =
            {
                .unit_rows = cdef_unit_rows(sequence.mi_rows),
                .unit_cols = cdef_unit_cols(sequence.mi_cols),
                .anchor = search.cdef_anchor,
                .has_coded_block = search.cdef_coded,
            },
        .luma = plan.luma,
        .chroma = plan.chroma,
        .stats = search.cdef_stats,
        .max_strengths = plan.max_strengths,
        .damping = search.cdef_damping,
        .on_skip_adaptive = cdef_on_skip_mode(sequence) == CdefOnSkipTxfm::Adaptive,
        // The errors are of the measured blocks only, so the bits weigh that much less.
        .rdmult = std::max<int64_t>(picture.rdmult / plan.block_step, 1),
        .kernels = cdef_search_kernels(*sequence.kernels),
    };
    state.params.cdef = choose_cdef(input, search.cdef_scratch, state.params.cdef_idx);
}

// CCSO, restoration and GDF keep their plan and statistics together. Each
// enabled search assigns one unit per superblock row of the picture's grid.
template<auto Member, class Scratch = std::monostate>
constexpr FilterSearchPass<Scratch> row_search_pass{
    .units =
        [](SequenceControl const& grid, PictureControl const& picture) {
            return (picture.coding->filters.*Member).level == 0 ? 0 : grid.sb_rows;
        },
    .measure =
        [](SequenceControl const& grid, PictureControl& picture, Scratch& scratch, int row) {
            auto& search = picture.coding->filters.*Member;
            if constexpr (std::same_as<Scratch, std::monostate>) {
                search.measure(grid, picture, row);
            } else {
                search.measure(grid, picture, row, scratch);
            }
        },
    .decide =
        [](SequenceControl const& grid, PictureControl& picture) {
            (picture.coding->filters.*Member).decide(grid, picture);
        },
};

} // namespace

FilterSearchPass<std::monostate> const ccso_search_pass =
    row_search_pass<&LoopFilterState::ccso_search>;
FilterSearchPass<RestorationScratch> const restoration_search_pass =
    row_search_pass<&LoopFilterState::restoration_search, RestorationScratch>;
FilterSearchPass<std::monostate> const gdf_search_pass =
    row_search_pass<&LoopFilterState::gdf_search>;

FilterSearchPass<FilterSearchScratch> const deblock_search_pass{
    .units = deblock_search_units,
    .measure = deblock_search_row,
    .decide = decide_deblocking,
};

FilterSearchPass<std::monostate> const cdef_search_pass{
    .units = cdef_search_units,
    .measure = cdef_search_row,
    .decide = decide_cdef,
};

void FilterSearchState::reset() {
    deblock_plan = {};
    deblock_start = {};
    deblock_candidates = {};
    cdef_plan = {};
}

bool deblocking_search_possible(SequenceControl const& sequence) {
    return std::ranges::any_of(sequence_search_features(sequence), [](auto const& features) {
        return features.deblock_level != 0;
    });
}

bool cdef_search_possible(SequenceControl const& sequence) {
    return std::ranges::any_of(sequence_search_features(sequence), [](auto const& features) {
        return features.cdef_level != 0;
    });
}

CdefOnSkipTxfm cdef_on_skip_mode(SequenceControl const& sequence) {
    return cdef_search_possible(sequence) ? CdefOnSkipTxfm::Adaptive : CdefOnSkipTxfm::AlwaysOn;
}

FilterMemory filter_memory(PictureControl const& picture) {
    LoopFilterState const& state = picture.coding->filters;
    FilterMemory memory{
        .deblocking_delta_q = state.search.deblock_start,
        .temporal_layer = picture.temporal_layer,
    };
    // An edge kind the picture does not filter keeps what it started from.
    for (size_t i = 0; i < 4; ++i) {
        if (state.params.deblocking.apply[i]) {
            memory.deblocking_delta_q[i] = state.params.deblocking.delta_q[i];
        }
    }
    return memory;
}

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
    if (sequence.filters.ccso || filter_levels(sequence.picture_features({}), true).ccso != 0
        || filter_levels(sequence.picture_features({.is_intra = false}), true).ccso != 0) {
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
    search.reset();
}

int deblocking_par_bits(SequenceControl const& sequence) {
    if (deblocking_search_possible(sequence)) {
        return 5;
    }
    int bits = 2;
    for (int const delta : sequence.filters.deblocking_delta_q) {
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
    FilterLevels const levels = filter_levels(picture.features, picture.plan.is_reference);
    params.reset();
    state.search.reset();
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
        state.search.deblock_start = params.deblocking.delta_q;
        plan_deblock_search(sequence, picture);
    }

    // gdf_params (5.18.7.9). gdf_per_block is coded only when the frame holds more than one GDF
    // block; GdfBlks alternate in a checkerboard.
    if (config.gdf || levels.gdf != 0) {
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
        // CDEF filters skipped blocks where no search chooses.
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
        plan_cdef_search(sequence, picture);
    }

    // lr_params (5.18.7.11).
    if (config.restoration || levels.restoration != 0) {
        choose_restoration(sequence, state, picture.qindex, params);
        params.restoration_units.cfl_ds_filter_index = std::to_underlying(picture.cfl_filter);
    }

    // ccso_params (5.18.7.12).
    if (config.ccso || levels.ccso != 0) {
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
    prepare_gdf_search(sequence, picture, levels.gdf);
    prepare_restoration_search(picture, levels.restoration);
    prepare_ccso_search(sequence, picture, levels.ccso);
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
    std::array<PlaneView, 3> planes{};
    int const count = picture.reconstruction->plane_count();
    for (int plane = 0; plane < count; ++plane) {
        planes[static_cast<size_t>(plane)] = picture.reconstruction->coded_plane(plane);
    }
    deblock_superblock_rows(
        deblock_params(sequence, state),
        deblock_layout(state.facts),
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
        // The search ran the direction search of every block.
        .analysis = state.search.cdef_plan.search
                        ? std::span<CdefBlockAnalysis const>(state.search.cdef_analysis)
                        : std::span<CdefBlockAnalysis const>(),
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

GdfInputs make_gdf_inputs(SequenceControl const& sequence, PictureControl& picture) {
    auto const& state = picture.coding->filters;
    auto const& params = state.params;
    if (!params.gdf) {
        std::unreachable();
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

    return {.params = frame_params, .picture = gdf_picture};
}

// Filters the stripes that end in the superblock row (luma rows [Y0 - 8, Y1 - 8), see
// `gdf_row_access`) of the reconstruction in place, reading the same rows of CdefFrame and the
// saved deblocked rows. Rows do not wait for each other.
void gdf_superblock_row(SequenceControl const& sequence, PictureControl& picture, int sb_row) {
    if (!picture.coding->filters.params.gdf) {
        return;
    }
    auto const input = make_gdf_inputs(sequence, picture);
    gdf_filter_rows(input.params, input.picture, superblock_samples(sequence), sb_row, 1);
}

} // namespace nyav2
