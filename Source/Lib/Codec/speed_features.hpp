#pragma once

#include "Globals/contracts.hpp"

#include <cstddef>
#include <cstdint>
#include <optional>
#include <span>
#include <string_view>

namespace nyav2 {

// Speed preset, 0 (slowest, best compression) to 13 (fastest), numbered as in SVT-AV1.
//
// Only `speed_features.cpp` and the code that parses the user's configuration may name this
// type; `lint` enforces it. Everything else reads the feature levels derived from it, so
// tuning a preset never means editing search code.
struct Preset {
    int value = 8;
};

inline constexpr int min_preset = 0;
inline constexpr int max_preset = 13;

[[nodiscard]] constexpr bool is_valid(Preset preset) {
    return preset.value >= min_preset && preset.value <= max_preset;
}

// The intra coding tools the sequence header turns on. A tool that is off here is off for
// every picture, whatever the picture features say.
struct IntraToolSet {
    bool cfl = false; // enable_cfl_intra: chroma from luma
    bool mhccp = false; // enable_mhccp: multi-hypothesis chroma from luma
    bool dip = false; // enable_dip: data-driven luma prediction
    bool mrls = false; // enable_mrls: multiple reference lines for directional luma modes
    bool ist = false; // enable_intra_ist: secondary transforms of intra luma blocks

    friend constexpr bool operator==(IntraToolSet const&, IntraToolSet const&) = default;
};

// The inter coding tools the sequence header turns on. A tool that is off here is off for
// every picture, whatever the picture features say.
struct InterToolSet {
    bool cwp = false; // enable_cwp: compound weights other than the plain average
    bool local_warp = false;
    bool warp_delta = false;
    bool warp_mv = false;
    bool warp_extend = false;
    bool global_motion = false;
    bool bawp = false;
    bool wedge = false; // enable_masked_compound: compounds blended along a wedge
    bool refinemv = false; // enable_refinemv: the decoder refines a compound's vectors
    bool tip_output = false; // allow header-only TIP output with --tip 1
    bool tip = false; // temporal interpolated prediction
    bool inter_intra = false; // smooth and wedge inter-intra prediction
    bool switchable_filter = false; // choose the interpolation filter per block
    bool mvd_sign_derive = false; // derive the final sign for coarse motion vector differences
    bool adaptive_mvd = false; // adaptive motion vector differences (enable_adaptive_mvd)
    bool jmvd = false; // project one coded difference onto the other compound reference
    bool flex_mvres = false; // per-block motion vector precision (enable_flex_mvres)

    friend constexpr bool operator==(InterToolSet const&, InterToolSet const&) = default;
};

// The tools the sequence header turns on that need no search of their own: the decoder derives
// what they add from what the stream already codes.
struct DerivedToolSet {
    // enable_refmvbank: the bank of the vectors of recently coded blocks, which the vector
    // stacks read after the spatial and temporal candidates.
    bool ref_mv_bank = false;
    // enable_chroma_dctonly off: a chroma transform takes the type the decoder derives, an inter
    // block's from its first luma transform and an intra block's from its chroma mode. Off,
    // every chroma transform is DCT_DCT.
    bool chroma_tx_types = false;

    friend constexpr bool operator==(DerivedToolSet const&, DerivedToolSet const&) = default;
};

// Choices that hold for the whole sequence.
struct SequenceFeatures {
    // Temporal layers of the prediction structure; the mini-GOP has 2^(levels-1) pictures.
    uint8_t hierarchical_levels = 1;
    // Pictures the encoder may look at beyond the current one, in decode order.
    uint8_t lookahead = 0;
    // Superblock width in samples: 64, 128 or 256.
    uint16_t superblock_size = 128;
    // Coding tools the sequence header turns on. A tool that is off here is off for every
    // picture, whatever the picture features say.
    bool ext_partitions = false; // enable_ext_partitions: the 3-way and 4-way partitions
    bool uneven_4way_partitions = false; // enable_uneven_4way_partitions (needs the above)
    IntraToolSet intra_tools{};
    InterToolSet inter_tools{};
    DerivedToolSet derived_tools{};
};

// What mode decision and the filter searches need to know about a picture's place in the
// prediction structure. This is the whole input of the per-picture derivation.
struct PictureTraits {
    bool is_intra = true;
    bool is_reference = true;
    uint8_t temporal_layer = 0;
};

// Feature levels of one picture. 0 turns a tool off. A higher level searches more. The
// meaning of each level belongs to the code that reads it: the pruning knobs (`intra_*`,
// `tx_*`, `*_partition_*`) are read only by the `preset` candidate policy
// (`Codec/candidate_policy.cpp`), never by the search itself.
struct PictureFeatures {
    // Extended partition types to test: 0 none, 1 adds the 3-way types, 2 adds the 4-way types.
    // Only where the sequence turns them on.
    uint8_t ext_partition_level = 0;
    // HORZ and VERT, the only way down the tree below 128x128. 0: a quadtree (a square is
    // coded whole or split by HORZ into rectangles that split into squares). From 1 a
    // rectangle may be coded whole, and the split that makes it thinner is tried 1 never, 2
    // one level below a square block, 3 two levels, 4 at every level.
    uint8_t rect_partition_level = 1;
    // 1: stop trying partitions of a block once PARTITION_NONE codes no coefficient.
    uint8_t partition_early_exit = 0;
    // How cheap a PARTITION_NONE without coefficients must be to end the search
    // (`partition_early_exit`; avm-enc's partition_search_breakout): 0 any; 1 to 3 at most
    // about 8, 4 or 2 bits per sample at the search's lambda. An inter skip that leaves a large
    // error behind is no reason to stop splitting.
    uint8_t partition_exit_cost = 0;
    // A partition of several blocks abandoned once its blocks before the last cost more per
    // sample than the best partition so far, scaled (SVT-AV1's early_exit_th, the ticket's
    // "first children already cost more than the parent"): 0 never; 1 to 3 at 7/8, 3/4 or 5/8
    // of it.
    uint8_t partition_child_exit = 0;
    // The block sides motion estimation predicts for each area of an inter picture: an aligned
    // square is predicted whole where its squared SAD per sample is at most a fraction of the
    // squared error a bit is worth at the search's lambda. 0 no prediction; 1 to 3 at 1, 2 or 4
    // times that error.
    uint8_t partition_depth_prediction = 0;
    // The depths searched around the predicted sides (SVT-AV1's depth refinement), as levels
    // below the finest and above the coarsest side predicted over the block: 0 every depth;
    // 1 two below and two above; 2 one below and two above; 3 one below and one above; 4 one
    // below and none above.
    uint8_t partition_depth_window = 0;
    // PARTITION_NONE skipped for a square of 32x32 or more whose left and above neighbours are
    // much smaller (avm-enc's adaptive partition search order, SVT-AV1's s_depth): 0 off; 1
    // both at most a quarter of its side; 2 both at most half of it; 3 either at most half.
    uint8_t partition_none_skip = 0;
    // Rectangles only where motion estimation points at them, in inter pictures: a rectangle is
    // coded whole only where the aligned squares that tile it match with one reference and
    // vectors within a tolerance while the quadrants of the square it lies in do not; a split
    // into rectangles is tried only where one of them is such a rectangle, and a square splits
    // only in the directions that lead to one (HORZ when none does). 0 off; 1 to 3 a tolerance
    // of 2, 1 or 0 full samples.
    uint8_t partition_rect_motion = 0;
    // The partition model asked after PARTITION_NONE of a block at least 32 samples wide and
    // high (avm-enc's partition MLP, Codec/learned_models.hpp): the search of the block ends
    // there when the model scores NONE above every other partition. 0 off; from 1 the lead NONE
    // needs, `level - 1` eighths of a logit. Intra and inter pictures take their own ladders.
    uint8_t partition_none_stop = 0;

    // Blocks with a side of 128. 1 tries them, 2 forces them wherever legal.
    uint8_t large_blocks = 0;
    // Try secondary transforms on the winning primary only, above an EOB threshold.
    uint8_t ist_group_pruning = 0;
    // Stop on a sparse 16x16 leaf with similar reconstruction errors in all quadrants.
    uint8_t partition_flat_exit = 0;
    // Drop references far behind the best pre-search SAD before full motion search.
    uint8_t ref_sad_pruning = 0;
    // Limit elongated and competing splits by the direction of the source gradient.
    uint8_t partition_shape_pruning = 0;
    // End type search before refinement if even the best rounding is far beyond the bound.
    uint8_t tx_bound_pruning = 0;
    // Tighten the SATD shortlist by rank, then the plain-transform shortlist by RD cost.
    uint8_t intra_rank_pruning = 0;
    // Luma angle deltas: 0 none, 1 +-1 on the directional modes the source gradients favour,
    // 2 every delta of every directional mode.
    uint8_t intra_angle_delta_level = 1;
    // Drop directional luma modes whose direction carries little source gradient energy: 0 off,
    // 1 to 3 from mild to strong.
    uint8_t intra_gradient_pruning = 1;
    // Luma modes that reach the exact stage after the prediction-cost stage; 255 for all.
    uint8_t intra_luma_exact_count = 4;
    // Of those, the modes that search transform partitions and types after the plain
    // transform ranked them; 255 for all.
    uint8_t intra_luma_refine_count = 2;
    // Chroma modes: 0 DC and the luma mode, 1 adds V, H, SMOOTH and PAETH, 2 every mode.
    uint8_t intra_chroma_level = 1;
    // Chroma modes that reach the exact stage; 255 for all.
    uint8_t intra_chroma_exact_count = 2;
    // Chroma from luma, where the sequence turns it on: 0 off; 1 the derived alpha and the
    // explicit alphas within 1 of the alpha fitted to the source on each plane, 2 within 2, 3
    // every explicit alpha.
    uint8_t intra_cfl_level = 1;
    // Chroma from luma alphas that reach the exact stage after the prediction-cost stage; 255
    // for all.
    uint8_t intra_cfl_exact_count = 2;
    // Multi-hypothesis chroma from luma, where the sequence turns it on: 0 off; 1 the direction
    // of the co-located luma sample; 2 all three directions.
    uint8_t intra_mhccp_level = 1;
    // DIP: 0 off, 1 intra pictures up to 32x32, 2 every eligible block.
    uint8_t intra_dip_level = 0;
    // Reference lines for the best directional luma mode, where the sequence turns MRLS on: 0
    // line 0 only; 1 best by SATD on likely directions of 8..32 blocks; 2 all lines.
    uint8_t intra_mrl_level = 1;
    // Secondary transforms of intra luma blocks, where the sequence turns IST on: 0 none; 1 the
    // three kernels of the most probable set; 2 of the three most probable sets; 3 of every set.
    uint8_t intra_ist_level = 1;
    // Intra blocks of inter pictures (SVT-AV1's intra levels by picture type and its mode
    // decision class and candidate thresholds). The intra levels above take their own ladders
    // in inter pictures.
    // 1: the search tries a block's inter candidates before its intra modes, so the intra search
    // is bounded by the best inter cost, which also competes in its plain-transform stage.
    uint8_t intra_after_inter = 0;
    // Luma modes: 0 every mode the levels above allow; 1 DC, SMOOTH, V and H; 2 DC only.
    uint8_t intra_mode_reduction = 0;
    // The margin, in percent above the best plain-transform cost (the best inter cost among
    // them with `intra_after_inter`), beyond which a luma mode is not refined
    // (`Candidates::refine_margin`); 255 for none.
    uint8_t intra_refine_margin = 255;
    // The margin, in percent above the least prediction cost, beyond which an inter candidate
    // does not reach the exact stage (`Candidates::exact_margin`); 255 for none.
    uint8_t inter_exact_margin = 255;
    // Cross-chroma transform: 0 off, 1 the strongest rotation, 2 all six rotations.
    uint8_t cctx_level = 0;
    // Secondary transforms of inter luma blocks: 0 off, 1 all three kernels of set 0.
    uint8_t inter_ist_level = 0;
    // Minimum transform partition level on inter blocks, with the same levels as below.
    uint8_t inter_tx_partition_level = 0;
    // Transform partitions: 0 none, 1 adds SPLIT, 2 adds HORZ and VERT, 3 every partition.
    uint8_t tx_partition_level = 1;
    // Primary transform types: 0 DCT_DCT only, 1 two, 2 four, 3 every type of the set.
    uint8_t tx_type_level = 1;
    // Primary transform types chosen by AVM's transform type networks where they cover the
    // transform size (both sides at most 16), for inter blocks and for intra blocks: 0 the
    // fixed list of `tx_type_level`; from 1 DCT_DCT and that many other types, the networks'
    // best, never more types than the fixed list has. A larger transform keeps the fixed list.
    uint8_t tx_type_net_inter = 0;
    uint8_t tx_type_net_intra = 0;
    // 1: stop trying transform types of a block once one codes no coefficient.
    uint8_t tx_type_early_exit = 1;
    // Of the transform types tried, those (best first by their cost with plain rounding) that
    // the trellis quantizes again; 255 for all.
    uint8_t tx_type_trellis_count = 1;
    // How the search chooses levels (Codec/rdoq.hpp): 0 plain rounding; 1 the whole-block
    // search for TCQ blocks and the trellis with its fast options for the others; 2 the
    // trellis with its fast options; 3 with its full options.
    uint8_t quantizer_level = 3;
    // Motion estimation ahead of mode decision (Codec/motion_estimation.hpp): 0 none (intra
    // pictures); from 1 the hierarchical search and the window search of every aligned block,
    // with the window radius `motion_search_radius` around each of the hierarchical search's
    // best `motion_search_level` centres.
    uint8_t motion_search_level = 1;
    // Half the side of the full-sample window around each motion estimation centre.
    uint8_t motion_search_radius = 8;
    // How NEWMV refines a whole-sample vector to the picture's precision
    // (`subpel_refinement`), per step of the precision: 0 the square of eight vectors around
    // a centre that moves twice; 1 the square around a centre that moves once; 2 SVT-AV1's
    // tree with its second level; 3 the tree's first level alone.
    uint8_t subpel_search_level = 0;
    // The references motion estimation searches and the inter search tries, nearest first
    // (the policy ranks them).
    uint8_t inter_reference_count = 2;
    // Vector predictors (DRL entries) the inter search tries per reference: NEARMV takes each,
    // NEWMV refines around each.
    uint8_t inter_predictor_count = 2;
    // Inter candidates that reach the exact stage (transform search on the residual) after
    // the prediction-cost stage; 255 for all.
    uint8_t inter_exact_count = 3;
    // Pairs of the ranked references the inter search tries as compounds (the plain average);
    // 0 turns reference_select off.
    uint8_t inter_compound_count = 2;
    // Joint refinement of a compound's vectors (`inter_tool_plan`), in the prediction-cost
    // stage: each new vector searched again against the other list's prediction. 0 none: the
    // pair takes each reference's NEWMV vector; 1 the best NEW_NEWMV candidate within 10% of
    // the best candidate; 2 the best two within 25%, NEW_NEARMV and NEAR_NEWMV as well;
    // 3 every such candidate, NEW_NEWMV twice round.
    uint8_t inter_joint_search = 0;
    // Compound weights (cwp_idx, `inter_tool_plan`), tried in the prediction-cost stage on the
    // NEAR_NEARMV candidates nearest the best: 0 none; 1 the best pair, the weights in the
    // fast order; 2 the best two pairs; 3 every pair and every weight.
    uint8_t inter_cwp_level = 0;
    // Wedge compounds (COMPOUND_WEDGE, `inter_tool_plan`), tried in the prediction-cost stage
    // on the compound candidates nearest the best, the wedges ranked by prefix sums: 0 none;
    // 1 the best pair and its best wedge; 2 the best two pairs, two wedges each; 3 every
    // pair, four wedges each.
    uint8_t inter_wedge_level = 0;
    // Refine MV (use_refinemv, `inter_tool_plan`): the decoder searches a compound's vectors
    // again, a tile of 16x16 at a time, where the two references lie at equal distances on
    // either side of the frame. 0 none; 1 NEAR_NEARMV only, which the syntax refines without
    // a flag; 2 the best compound with a new vector, within 10% of the best candidate, is
    // also tried refined; 3 every such compound.
    uint8_t inter_refinemv_level = 0;
    bool inter_intra = false;
    bool switchable_filter = false;
    bool adaptive_mvd = false;
    bool jmvd = false;
    bool flex_mvres = false;
    // 1: skip_mode_present, and the search tries skip mode for each block that can code it.
    uint8_t inter_skip_mode = 1;
    // 1: use_ref_frame_mvs, the references' saved motion projected onto the frame for the
    // temporal candidates of the vector stacks.
    uint8_t inter_ref_frame_mvs = 1;
    // FrameMvPrecision: 0 one sample, 1 half, 2 quarter, 3 eighth.
    uint8_t inter_mv_precision = 2;
    // interpolation_filter of an inter frame. 0 to 3 are that value: EIGHTTAP, EIGHTTAP_SMOOTH,
    // EIGHTTAP_SHARP, BILINEAR. From 4 it is the one of EIGHTTAP and EIGHTTAP_SHARP with the
    // least motion-compensated error on a sample of blocks (`choose_interpolation_filter`):
    // those of every fourth 64x64 area of every fourth row at 4, every second of every second
    // row at 5 and every area at 6.
    uint8_t inter_frame_filter = 0;
    // primary_ref_frame of an inter frame, the reference whose saved CDFs it starts from: 0 the
    // one the decoder derives; from 1 the one whose CDFs code the frame's tiles in the fewest
    // bytes, among the derived one and the decoder's second choice at 1, and among every
    // inter reference at 2. Each candidate costs one more pass of the tile writer. 3 signals
    // the best of the other inter references even where the derived one is cheaper: it loses
    // bytes, and exists so that tests reach the signalled header.
    uint8_t primary_ref_search = 0;
    // The search of DfDeltaQ (`preset_deblock_plan` in Codec/filter_search.hpp): 0 the
    // configured offsets, 1 to 4 a search on more pictures, rows and offsets.
    uint8_t deblock_level = 0;
    // The search of the CDEF strengths (`preset_cdef_plan`): 0 the configured strengths, 1 to 5
    // a search over more strengths.
    uint8_t cdef_level = 0;
    // CCSO search. 1 uses axial edges on references, 2 adds diagonals, 3 all supports.
    uint8_t ccso_level = 0;
    // Wiener search. 1 uses one class on references, 2 up to four, 3 up to sixteen.
    uint8_t restoration_level = 0;
    // GDF search. 1 uses two quantizer classes on references, 2 uses all four.
    uint8_t gdf_level = 0;

    friend constexpr bool operator==(PictureFeatures const&, PictureFeatures const&) = default;
};

// A level set by hand in place of the preset's, in the pictures it names.
enum class FeaturePictures : uint8_t {
    All,
    Intra,
    Inter,
};

struct FeatureOverride {
    uint8_t PictureFeatures::* field = nullptr;
    uint8_t level = 0;
    FeaturePictures pictures = FeaturePictures::All;

    friend constexpr bool operator==(FeatureOverride const&, FeatureOverride const&) = default;
};

// The most overrides a configuration carries.
inline constexpr size_t max_feature_overrides = 16;

// Shared by the command line, its help and the encoder configuration check.
struct FeatureOption {
    std::string_view name;
    uint8_t PictureFeatures::* field;
    uint8_t maximum;
};

[[nodiscard]] std::span<FeatureOption const> feature_options();
[[nodiscard]] bool valid_feature_override(FeatureOverride const& value);

// An override as text: `name=level`, `name@intra=level` or `name@inter=level`, where `name` is
// a settable field of `PictureFeatures` and `level` is in its inclusive range from 0 to maximum.
// Nothing for any other text.
[[nodiscard]] std::optional<FeatureOverride> parse_feature_override(std::string_view text);

// Sets the levels the overrides name for a picture of `traits`, in order.
void apply_feature_overrides(
    std::span<FeatureOverride const> overrides,
    PictureTraits traits,
    PictureFeatures& features
);

[[nodiscard]] SequenceFeatures derive_sequence_features(Preset preset) NY_PRE(is_valid(preset));

// The levels of a tool the sequence turns off are 0; those of a tool it turns on are at least
// 1 (the user may turn on a tool the preset leaves off).
[[nodiscard]] PictureFeatures derive_picture_features(
    Preset preset,
    PictureTraits traits,
    IntraToolSet const& tools,
    InterToolSet const& inter_tools
) NY_PRE(is_valid(preset));

} // namespace nyav2
