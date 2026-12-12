#pragma once

#include "Bitstream/frame_header.hpp"
#include "Common/sample.hpp"
#include "Filter/cdef_frame.hpp"
#include "Filter/cdef_search.hpp"
#include "Globals/contracts.hpp"

#include <array>
#include <cstddef>
#include <cstdint>
#include <inplace_vector>
#include <optional>
#include <span>
#include <vector>

// The parameter searches of the in-loop filters: what a search tries (a plan, which the
// candidate policy answers from the picture's feature levels) and how the frame's parameters
// follow from what the trials measured. Everything here is a function of its arguments: the
// stages in `Codec/loop_filter.hpp` gather the measurements per superblock row and call the
// decisions once per picture.
//
// A search is a statistics pass between two filters of the chain: units of superblock rows
// measure in parallel into tables of the coding state, and one decision per picture reads the
// tables before the filter that uses the parameters starts. Deblocking and CDEF are searched
// this way; CCSO, loop restoration and GDF can add theirs on the same pattern.

namespace nyav2 {

// What a later picture may take over from a coded one (a reference of it): the parameters its
// searches chose. Published with the reconstruction.
struct FilterMemory {
    // DfDeltaQ: luma vertical edges, luma horizontal edges, U, V.
    std::array<int8_t, 4> deblocking_delta_q{};
    uint8_t temporal_layer = 0;

    friend constexpr bool operator==(FilterMemory const&, FilterMemory const&) = default;
};

// What the plans of a picture's searches follow from.
struct FilterSearchFeatures {
    uint8_t deblock_level = 0;
    uint8_t cdef_level = 0;
    bool is_intra = true;
    uint8_t temporal_layer = 0;
};

// --- Deblocking ---------------------------------------------------------------------------------

// How a picture gets its DfDeltaQ.
struct DeblockSearchPlan {
    // Trial-filter the picture. Without it the offsets are the start's.
    bool search = false;
    // Start from the offsets of a reference (`FilterMemory`), the one of the picture's own
    // temporal layer if it has one, instead of the configured offsets.
    bool from_reference = false;
    // Offsets tried on each side of the start, 1 or 2.
    uint8_t radius = 1;
    // Every `row_step`-th superblock row is filtered on trial.
    uint8_t row_step = 1;
    // Also try offsets that differ between luma's vertical and horizontal edges.
    bool split_luma = false;

    friend constexpr bool operator==(DeblockSearchPlan const&, DeblockSearchPlan const&) = default;
};

inline constexpr int deblock_search_levels = 5;

// The plan of the preset levels: 0 the configured offsets (as before any search); 1 a search
// on pictures of the two lowest temporal layers, on a quarter of the rows, and the nearest
// reference's offsets elsewhere; 2 a search on every picture, on a quarter of the rows; 3 on
// half of the rows with split luma offsets; 4 on every row, two steps each way.
[[nodiscard]] DeblockSearchPlan preset_deblock_plan(FilterSearchFeatures const& features);

// DfDeltaQ of the range df_par_bits can code.
[[nodiscard]] constexpr bool deblock_offset_codable(int offset, int par_bits) {
    auto const half = static_cast<int>(1U << static_cast<unsigned>(par_bits - 1));
    return offset >= -half && offset < half;
}

inline constexpr size_t max_deblock_luma_candidates = 13;
inline constexpr size_t max_deblock_chroma_candidates = 5;

// The offsets a search tries. `luma` holds pairs of the vertical and the horizontal edges'
// DfDeltaQ, sorted by the vertical one, so that trials sharing a vertical pass are adjacent;
// `chroma` the offsets tried for U and for V, relative to each plane's own start.
struct DeblockCandidates {
    std::inplace_vector<std::array<int8_t, 2>, max_deblock_luma_candidates> luma;
    std::array<std::inplace_vector<int8_t, max_deblock_chroma_candidates>, 2> chroma;
};

// The candidates of `plan` around `start` (DfDeltaQ of luma vertical, luma horizontal, U, V),
// each inside what `par_bits` can code. The start itself is always one of them.
[[nodiscard]] DeblockCandidates deblock_candidates(
    DeblockSearchPlan const& plan,
    std::array<int8_t, 4> const& start,
    int par_bits
) NY_PRE(par_bits >= 2 && par_bits <= 5) NY_PRE(plan.radius >= 1 && plan.radius <= 2);

// What the trials of one picture measured, added up over the sampled rows: the distortion
// (`pixel_distortion` of the squared error against the source) of each plane unfiltered, then
// of luma under each luma candidate, then of U and of V under each chroma candidate.
[[nodiscard]] constexpr size_t deblock_stats_size(DeblockCandidates const& candidates) {
    return 3 + candidates.luma.size() + candidates.chroma[0].size() + candidates.chroma[1].size();
}

// The frame's deblocking parameters from the measured errors: per plane the candidate with
// the least D + lambda * R (R the bits of its df_delta_q), or no filtering where that is
// better (AVM's criterion, `av2_pick_filter_level`). Equal costs go to the candidate nearest
// the start. Chroma is filtered only if luma is (apply_deblocking_filter, 5.18.5.2).
[[nodiscard]] DeblockingParams choose_deblocking(
    DeblockCandidates const& candidates,
    std::span<int64_t const> stats,
    std::array<int8_t, 4> const& start,
    int64_t rdmult,
    int par_bits,
    int plane_count
) NY_PRE(stats.size() == deblock_stats_size(candidates)) NY_PRE(!candidates.luma.empty());

// --- CDEF ---------------------------------------------------------------------------------------

inline constexpr size_t max_cdef_candidates = 64;

// How a picture gets its CDEF strengths.
struct CdefSearchPlan {
    bool search = false;
    // The strengths measured for luma and for chroma; entry 0 of each is no filtering.
    std::inplace_vector<CdefStrengthPair, max_cdef_candidates> luma;
    std::inplace_vector<CdefStrengthPair, max_cdef_candidates> chroma;
    // 1 measures every 8x8 block, 2 a checkerboard of them.
    uint8_t block_step = 1;
    // The longest strength list the frame may signal, 1 to 8.
    uint8_t max_strengths = 8;
};

inline constexpr int cdef_search_levels = 6;

// The plan of the preset levels: 0 the configured strengths with `cdef_idx` by position (as
// before any search); 1 to 5 a search over growing sets of strengths, 5 being all 64 of each
// plane; 1 and 2 measure a checkerboard of the blocks. See the definition for the sets.
[[nodiscard]] CdefSearchPlan preset_cdef_plan(FilterSearchFeatures const& features);

// CdefDamping from the quantizer, as AVM picks it (`av2_cdef_search`): 3 plus a sixty-fourth of
// the 8-bit quantizer index, at most 6.
[[nodiscard]] int cdef_damping_of(int qindex, BitDepth depth);

// The picture's units as the strength decision sees them.
struct CdefUnitLayout {
    int unit_rows = 0;
    int unit_cols = 0;
    // For each unit, the unit whose cdef_idx it shares: itself, or the first unit of a block
    // larger than a unit that covers it (read_cdef, 5.20.10.1).
    std::span<uint32_t const> anchor;
    // For each unit, whether one of its blocks is not skipped, so that the unit codes a
    // cdef_idx when cdef_on_skip_txfm_frame_enable is 0.
    std::span<uint8_t const> has_coded_block;
};

struct CdefDecisionInput {
    CdefUnitLayout layout;
    std::span<CdefStrengthPair const> luma;
    std::span<CdefStrengthPair const> chroma; // empty for monochrome
    // `cdef_unit_stats_size` sums per unit, as `cdef_search_unit` writes them.
    std::span<uint64_t const> stats;
    int max_strengths = 8;
    int damping = 3;
    // The sequence codes cdef_on_skip_txfm_frame_enable per frame; otherwise it is 1.
    bool on_skip_adaptive = false;
    int64_t rdmult = 0;
    CdefSearchKernels kernels = {};
};

// Scratch of `choose_cdef`, kept between pictures so that nothing is allocated per picture.
struct CdefDecisionScratch {
    std::vector<uint64_t> luma;
    std::vector<uint64_t> chroma;
    std::vector<uint64_t> best;
    std::vector<uint64_t> totals;
    std::vector<uint32_t> groups;
};

// The frame's CDEF parameters and each unit's cdef_idx from the measured errors: for each
// list length up to `max_strengths` the list that a greedy search with refinement finds
// (SVT-AV1's `joint_strength_search_dual`), with each unit on its best entry, and of those and
// of no CDEF at all the least D + lambda * R; with `on_skip_adaptive`, the same with and
// without CDEF on skipped blocks. Returns nullopt for cdef_frame_enable 0. `unit_idx` gets -1
// where a unit codes no index.
[[nodiscard]] std::optional<CdefParams> choose_cdef(
    CdefDecisionInput const& input,
    CdefDecisionScratch& scratch,
    std::span<int8_t> unit_idx
) NY_PRE(!input.luma.empty()) NY_PRE(input.max_strengths >= 1 && input.max_strengths <= 8)
    NY_PRE(
        unit_idx.size()
        == static_cast<size_t>(input.layout.unit_rows) * static_cast<size_t>(input.layout.unit_cols)
    ) NY_PRE(input.layout.anchor.size() == unit_idx.size())
        NY_PRE(input.layout.has_coded_block.size() == unit_idx.size())
            NY_PRE(
                input.stats.size()
                == unit_idx.size() * cdef_unit_stats_size(input.luma.size(), input.chroma.size())
            );

} // namespace nyav2
