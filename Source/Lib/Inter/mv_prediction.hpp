#pragma once

#include "Common/block_size.hpp"
#include "Common/inter_mode.hpp"
#include "Common/mv.hpp"
#include "Common/order_hint.hpp"
#include "Common/prediction_mode.hpp"
#include "Globals/contracts.hpp"
#include "Inter/convolve.hpp"
#include "Inter/warp.hpp"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <inplace_vector>
#include <optional>
#include <span>
#include <vector>

// Motion vector prediction (AV2 spec 7.12): the candidate list of a block (find_mv_stack), the
// banks of recent motion vectors and warp models that feed it, the samples of the local warp
// fit (7.12.3), and the motion field it reads temporal candidates from (7.9).
//
// The process reads the mode info of decoded blocks through `MvRefGrid` and the projected
// motion field through `MotionField`. Both are plain data the encoder fills; this module never
// sees the encoder's own block records.
namespace nyav2 {

// AV2 spec constants (section 3).
inline constexpr int ref_mv_bank_size = 4;
inline constexpr int warp_param_bank_size = 4;
inline constexpr int bank_refs_per_frame = 9;
inline constexpr int max_rmb_sb_hits = 64;
inline constexpr int max_warp_sb_hits = 64;
inline constexpr int max_frame_distance = 31;
inline constexpr int intrabc_delay_pixels = 256;

// A value of the spec's RefFrame arrays. 0 to 6 name the frame's references in
// ref_frame_idx order (LAST_FRAME is 0); `inter_ref` makes them.
enum class RefFrame : int8_t {
    None = -1,
    Tip = 7,
    Intra = 8,
};

[[nodiscard]] constexpr bool is_frame_ref(RefFrame const ref) {
    return static_cast<int>(ref) >= 0 && static_cast<int>(ref) < refs_per_frame;
}

[[nodiscard]] constexpr RefFrame inter_ref(int const index) NY_PRE(
    index >= 0 && index < refs_per_frame
) {
    return static_cast<RefFrame>(index);
}

// The position of a reference in OrderHints, FrameDistance and the per-reference tables.
[[nodiscard]] constexpr size_t ref_index(RefFrame const ref) NY_PRE(is_frame_ref(ref)) {
    return static_cast<size_t>(ref);
}

// AV2 spec 5.20.5 is_inter_ref_frame: a reference of an inter prediction, TIP included.
[[nodiscard]] constexpr bool is_inter_ref_frame(RefFrame const ref) {
    return ref != RefFrame::Intra && ref != RefFrame::None;
}

// AV2 spec 7.9.4, get_mv_projection: `mv` covers `denominator` frames, the result covers
// `numerator`. A denominator of zero gives the zero vector, as Div_Mult[ 0 ] does.
[[nodiscard]] Mv get_mv_projection(Mv mv, int numerator, int denominator) NY_PRE(denominator >= 0);

// What the process reads of one decoded block of the current frame (spec arrays written in
// decode_block, read at any 4x4 position of the block).
struct MvRefBlock {
    int32_t mi_row = 0; // MiRowBase[ 0 ]
    int32_t mi_col = 0; // MiColBase[ 0 ]
    BlockSize size = BlockSize::Block4x4; // MiSizes[ 0 ]
    PredictionMode mode = PredictionMode::Dc; // YModes
    bool is_inter = false; // IsInters; 1 for intra block copy
    bool is_warp = false; // MotionModes >= LOCALWARP
    MotionMode motion_mode = MotionMode::Simple;
    bool tip_16x16 = false; // TipSizes16x16
    uint8_t cwp_idx = cwp_equal; // CwpIdxs
    MvPrecision precision = MvPrecision::EighthPel; // MvPrecisions
    bool use_amvd = false; // UsesAmvds
    InterpFilter filter = InterpFilter::EightTap; // InterpFilters
    std::array<RefFrame, 2> ref_frame{RefFrame::None, RefFrame::None}; // RefFrames
    std::array<Mv, 2> mv{}; // Mvs
    WarpModel warp{}; // WarpParams[ ][ ][ 0 ]; read only when `is_warp`
};

// One 4x4 unit of the current frame: the block that covers it, or -1 while that block is not
// decoded (the spec's "RefFrames has not been written for this frame"), and its SubMvs. A warp
// block stores the motion vector of each 8x8 sub-block's centre here; any other block its Mvs.
struct MvRefUnit {
    int32_t block = -1;
    std::array<Mv, 2> sub_mv{};
};

// The spatial scan of one block (7.12.2). All its references visit the same
// positions, with a possible temporal scan and the nearest count between groups.
struct MvSpatialScan {
    struct Point {
        MvRefBlock const* block;
        std::array<Mv, 2> const* sub_mv;
        int row;
        int col;
        int weight;
    };

    std::inplace_vector<Point, 9> points;
    size_t before_temporal = 0;
    size_t before_column = 0;
};

// The mode info of the current frame as the process sees it: `units` holds `mi_rows` rows of
// `stride` units, and a unit's `block` indexes `blocks`.
struct MvRefGrid {
    std::span<MvRefBlock const> blocks;
    std::span<MvRefUnit const> units;
    int stride = 0;
    int mi_rows = 0;
    int mi_cols = 0;

    // Optional scratch for all stacks of one block. Reset before changing the
    // block, its tile, or any of its decoded neighbours.
    std::optional<MvSpatialScan>* scan = nullptr;

    [[nodiscard]] MvRefUnit const& unit(int const row, int const col) const {
        return units
            [(static_cast<size_t>(row) * static_cast<size_t>(stride)) + static_cast<size_t>(col)];
    }

    // The decoded block at a position, or nullptr.
    [[nodiscard]] MvRefBlock const* block_at(int const row, int const col) const {
        int32_t const index = unit(row, col).block;
        return index < 0 ? nullptr : &blocks[static_cast<size_t>(index)];
    }
};

[[nodiscard]] constexpr bool mv_ref_grid_valid(MvRefGrid const& grid) {
    return grid.mi_rows > 0 && grid.mi_cols > 0 && grid.stride >= grid.mi_cols
           && grid.units.size()
                  >= static_cast<size_t>(grid.mi_rows) * static_cast<size_t>(grid.stride);
}

// The frame header values the process reads. Order hints are the spec's OrderHints of the
// frame's references, RESTRICTED_OH (-1) for a restricted one.
struct MvPredFrame {
    int mi_rows = 0;
    int mi_cols = 0;
    BlockSize sb_size = BlockSize::Block128x128; // SbSize
    int order_hint = 0; // OrderHint
    std::array<int, refs_per_frame> order_hints{}; // OrderHints
    std::array<int, refs_per_frame> frame_distance{}; // FrameDistance
    int num_past_refs = 0; // NumPastRefs
    int num_future_refs = 0; // NumFutureRefs
    RefFrame closest_past = RefFrame::None; // ClosestPast
    RefFrame closest_future = RefFrame::None; // ClosestFuture
    RefFrame orig_closest_past = RefFrame::None; // OrigClosestPast
    RefFrame orig_closest_future = RefFrame::None; // OrigClosestFuture
    std::array<WarpModel, refs_per_frame> gm_params{}; // gm_params
    std::array<WarpModelType, refs_per_frame> gm_type{}; // GmType
    MvPrecision frame_mv_precision = MvPrecision::EighthPel; // FrameMvPrecision
    bool frame_is_intra = false; // FrameIsIntra
    bool use_ref_frame_mvs = false;
    bool enable_mv_traj = false;
    bool enable_refmvbank = false;
    DrlReorder drl_reorder = DrlReorder::Disabled;
    int max_drl_bits_minus_1 = 0;
    int max_bvp_drl_bits_minus_1 = 0;
};

// The spec's tile bounds MiRowStart, MiRowEnd, MiColStart, MiColEnd (is_inside).
struct MiTile {
    int row_start = 0;
    int row_end = 0;
    int col_start = 0;
    int col_end = 0;
};

// The block whose candidates are built: its position, size and references (RefFrame; a single
// reference has `ref_frame[ 1 ]` None, intra block copy has Intra and None).
struct MvPredBlock {
    int mi_row = 0;
    int mi_col = 0;
    BlockSize size = BlockSize::Block8x8; // MiSize
    std::array<RefFrame, 2> ref_frame{RefFrame::None, RefFrame::None};
    bool skip_mode = false;
    bool use_intrabc = false;
    bool derive_wrl = false; // DeriveWrl
    MiTile tile{};
};

// The projected motion field of the current frame (spec 7.9) on its 8x8 grid: `width8` =
// MiCols >> 1 and `height8` = MiRows >> 1 positions, row by row.
struct MotionFieldSample {
    bool valid = false; // MotionFieldValid
    int8_t offset = 0; // MotionFieldOffset
    Mv mv{}; // MotionFieldMvs
};

// The trajectory of one reference at one 8x8 position (TrajValid, TrajMv).
struct TrajSample {
    bool valid = false;
    Mv mv{};
};

struct MotionField {
    int width8 = 0;
    int height8 = 0;
    std::vector<MotionFieldSample> samples;
    std::array<std::vector<TrajSample>, refs_per_frame> traj;

    [[nodiscard]] MotionFieldSample const& at(int const y8, int const x8) const {
        return samples
            [(static_cast<size_t>(y8) * static_cast<size_t>(width8)) + static_cast<size_t>(x8)];
    }

    [[nodiscard]] TrajSample const& traj_at(RefFrame const ref, int const y8, int const x8) const {
        return traj[ref_index(ref)]
                   [(static_cast<size_t>(y8) * static_cast<size_t>(width8))
                    + static_cast<size_t>(x8)];
    }
};

// An empty field of the frame's size: no position valid, no trajectory.
[[nodiscard]] MotionField make_motion_field(int mi_rows, int mi_cols) NY_PRE(
    mi_rows > 0 && mi_cols > 0
);

// Makes `field` the empty field of the frame's size, keeping its buffers when they are large
// enough, so a field kept from frame to frame allocates once.
void reset_motion_field(MotionField& field, int mi_rows, int mi_cols) NY_PRE(
    mi_rows > 0 && mi_cols > 0
);

[[nodiscard]] constexpr bool motion_field_valid(
    MotionField const& field,
    MvPredFrame const& frame
) {
    auto const size = static_cast<size_t>(field.width8) * static_cast<size_t>(field.height8);
    if (field.width8 != frame.mi_cols / 2 || field.height8 != frame.mi_rows / 2
        || field.samples.size() != size) {
        return false;
    }
    return std::ranges::all_of(field.traj, [size](auto const& traj) {
        return traj.size() == size;
    });
}

// Banks (spec RefMvBank*, WarpBank*, their hit counters)

// One RefMvBankParams entry: [ 0 ] the cwp index, [ 1 ] the reference key, [ 2..5 ] the two
// motion vectors.
struct RefMvBankEntry {
    uint8_t cwp_idx = 0;
    int16_t key = 0;
    std::array<Mv, 2> mv{};

    friend constexpr bool operator==(RefMvBankEntry const&, RefMvBankEntry const&) = default;
};

struct MvBanks {
    std::array<std::array<RefMvBankEntry, ref_mv_bank_size>, bank_refs_per_frame> ref_mv{};
    std::array<uint8_t, bank_refs_per_frame> ref_mv_size{}; // RefMvBankSize
    std::array<uint8_t, bank_refs_per_frame> ref_mv_start{}; // RefMvBankStart
    std::array<std::array<WarpModel, warp_param_bank_size>, refs_per_frame> warp{};
    std::array<uint8_t, refs_per_frame> warp_size{}; // WarpBankSize
    std::array<uint8_t, refs_per_frame> warp_start{}; // WarpBankStart
    int ref_mv_hits = 0; // RefMvBankHits
    int warp_hits = 0; // WarpBankHits
    int ref_mv_remain_hits = 0; // RefMvRemainHits
    int ref_mv_unit_hits = 0; // RefMvUnitHits
};

// AV2 spec 6.19.2.1 clear_left_context, the bank part: empties every bank at the start of a
// superblock row of a tile.
void clear_mv_banks(MvBanks& banks);

// AV2 spec 5.20.2.2 reset_refmv_bank at the superblock at (`mi_row`, `mi_col`): clears the hit
// counters and, unless the frame is intra or `top_row` (the first superblock row of the tile),
// loads the banks from up to four inter blocks along the row above.
void reset_refmv_bank(
    MvBanks& banks,
    MvRefGrid const& grid,
    MvPredFrame const& frame,
    int mi_row,
    int mi_col,
    bool top_row
) NY_PRE(mv_ref_grid_valid(grid));

// AV2 spec update_ref_mv_count for a luma (or shared) tree block.
void update_ref_mv_count(MvBanks& banks, BlockSize sb_size, int mi_row, int mi_col, BlockSize size);

struct BankBlock {
    BlockSize sb_size = BlockSize::Block128x128;
    int mi_row = 0;
    int mi_col = 0;
    BlockSize size = BlockSize::Block8x8;
};

// AV2 spec update_ref_mv_bank. `from_within_sb` is 1 for a block of the current superblock;
// then `block` feeds update_ref_mv_count.
void update_ref_mv_bank(
    MvBanks& banks,
    std::array<RefFrame, 2> ref_frame,
    std::array<Mv, 2> mvs,
    uint8_t cwp_idx,
    bool from_within_sb,
    BankBlock const& block
) NY_PRE(ref_frame[0] != RefFrame::None);

// AV2 spec 5.20.4.1 decode_block, the vector bank step after the residual of `block`, a block of
// the current superblock, in a frame with enable_refmvbank and no BRU: an inter block enters
// the bank and an intra block only moves the hit budget, until the superblock has made
// MAX_RMB_SB_HITS updates.
void record_block_in_banks(MvBanks& banks, BlockSize sb_size, MvRefBlock const& block);

// AV2 spec update_warp_param_bank. `params[ 1 ]` is read only for a compound block not taken
// from the superblock row above.
void update_warp_param_bank(
    MvBanks& banks,
    std::array<RefFrame, 2> ref_frame,
    std::array<WarpModel, 2> const& params,
    bool cand_from_sb_above
) NY_PRE(is_frame_ref(ref_frame[0]));

// Find MV stack (spec 7.12.2)

// The step of find_mv_stack that added a candidate. The syntax never reads it.
enum class MvSource : uint8_t {
    None,
    Spatial, // search stack, compound search stack (7.12.2.12, 7.12.2.13)
    TipNeighbour, // a TIP neighbour's motion (7.12.2.15, 7.12.2.17)
    Temporal, // the projected motion field (7.12.2.8)
    TemporalTrajectory, // the motion field, a trajectory for at least one list
    DerivedProjected, // single add derived by frame distance (7.12.2.16)
    DerivedTrajectory, // single or compound add derived by trajectory
    DerivedTip, // TIP add derived (7.12.2.18)
    DerivedPair, // compound add derived from two single candidates (7.12.2.14)
    Bank, // the reference MV bank (7.12.2.21)
    Global, // the global motion vector (7.12.2.20)
    Mixed, // insert_mvp_candidate (7.12.2.20)
    BlockVector, // the default block vectors of intra block copy (7.12.2.20)
};

// The step that added a warp candidate.
enum class WarpSource : uint8_t {
    None,
    Corner, // generate points from corners (7.12.2.3)
    Neighbour, // a warped neighbour (7.12.2.9)
    Bank, // the warp parameter bank
    Global, // gm_params
    Default, // Default_Warp_Params
};

// One entry of the candidate list: RefStackMv, RefStackCwp, RefStackRowOffset and
// RefStackColOffset at one index.
struct MvCandidate {
    std::array<Mv, 2> mv{};
    uint8_t cwp_idx = cwp_equal;
    int row_offset = 0;
    int col_offset = 0;
    MvSource source = MvSource::None;

    friend constexpr bool operator==(MvCandidate const&, MvCandidate const&) = default;
};

// The outputs of find_mv_stack. Entries at and past `count` keep their initial value.
struct MvStack {
    MvStack() = default;

    explicit MvStack(bool derive_wrl)
        : warp_params(derive_wrl ? size_t{max_warp_ref_candidates} : 0U)
        , warp_sources(warp_params.size()) {}

    std::array<MvCandidate, max_ref_mv_stack_size> candidates{}; // RefStack*
    int count = 0; // NumMvFound
    std::array<Mv, 2> global_mvs{}; // GlobalMvs
    // WarpParamStack has no entries unless DeriveWrl is set.
    std::inplace_vector<WarpModel, max_warp_ref_candidates> warp_params;
    std::inplace_vector<WarpSource, max_warp_ref_candidates> warp_sources;
    int warp_count = 0; // NumWarpFound
};

[[nodiscard]] constexpr bool sb_size_valid(BlockSize const size) {
    return size == BlockSize::Block64x64 || size == BlockSize::Block128x128
           || size == BlockSize::Block256x256;
}

// Single references are frame references (or Intra with `use_intrabc`); a compound pair is two
// inter references, TIP only first. The block lies in the tile and starts in the frame.
[[nodiscard]] constexpr bool mv_pred_block_valid(
    MvPredBlock const& block,
    MvPredFrame const& frame
) {
    auto const r0 = block.ref_frame[0];
    auto const r1 = block.ref_frame[1];
    bool const refs_ok = block.use_intrabc ? (r0 == RefFrame::Intra && r1 == RefFrame::None)
                                           : ((is_frame_ref(r0) || r0 == RefFrame::Tip)
                                              && (r1 == RefFrame::None || is_frame_ref(r1)));
    return refs_ok && (!block.derive_wrl || (is_frame_ref(r0) && r1 == RefFrame::None))
           && is_valid(block.size) && sb_size_valid(frame.sb_size)
           && block.mi_row >= block.tile.row_start && block.mi_row < block.tile.row_end
           && block.mi_col >= block.tile.col_start && block.mi_col < block.tile.col_end
           && block.tile.row_start >= 0 && block.tile.col_start >= 0
           && block.tile.row_end <= frame.mi_rows && block.tile.col_end <= frame.mi_cols
           && is_valid(frame.frame_mv_precision) && frame.max_drl_bits_minus_1 >= 0
           && frame.max_drl_bits_minus_1 + 2 <= max_ref_mv_stack_size
           && frame.max_bvp_drl_bits_minus_1 >= 0
           && frame.max_bvp_drl_bits_minus_1 + 2 <= max_ref_mv_stack_size;
}

// AV2 spec 7.12.2.2, WARPMV without a coded difference.
[[nodiscard]] Mv warp_predictor_mv(
    WarpModel const& model,
    MvPredBlock const& block,
    MvPredFrame const& frame
) NY_PRE(mv_pred_block_valid(block, frame));

// AV2 spec 7.12.2, find_mv_stack for `block` (isCompound is `ref_frame[ 1 ]` being a
// reference). `field` is read when use_ref_frame_mvs is set, or for a TIP neighbour.
[[nodiscard]] MvStack
find_mv_stack(MvPredBlock const& block, MvPredFrame const& frame, MvRefGrid const& grid, MotionField const& field, MvBanks const& banks) NY_PRE(
    mv_pred_block_valid(block, frame) && mv_ref_grid_valid(grid)
) NY_PRE(grid.mi_rows == frame.mi_rows && grid.mi_cols == frame.mi_cols) NY_PRE(motion_field_valid(field, frame));

// Find warp samples (spec 7.12.3)

// CandList[ ref ] and NumSamples[ ref ]: samples in 1/8 luma samples of the frame.
struct WarpSamples {
    std::array<WarpSample, least_squares_samples_max> samples{};
    int count = 0;

    [[nodiscard]] std::span<WarpSample const> used() const {
        return std::span<WarpSample const>(samples).first(static_cast<size_t>(count));
    }
};

// AV2 spec 7.12.3, find warp samples for the block's reference `ref_list`.
[[nodiscard]] WarpSamples
find_warp_samples(MvPredBlock const& block, MvPredFrame const& frame, MvRefGrid const& grid, int ref_list) NY_PRE(
    mv_pred_block_valid(block, frame) && mv_ref_grid_valid(grid)
) NY_PRE(grid.mi_rows == frame.mi_rows && grid.mi_cols == frame.mi_cols) NY_PRE(ref_list == 0 || ref_list == 1);

} // namespace nyav2
