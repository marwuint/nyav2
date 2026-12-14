#pragma once

#include "Globals/contracts.hpp"

#include <cstddef>
#include <cstdint>
#include <optional>
#include <span>
#include <string_view>

namespace nyav2 {

// Speed preset, 0 (slowest, best compression) to 13 (fastest), numbered as in SVT-AV1.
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
    // Extend constant-quality random access TPL to two mini-GOPs and limit its picture boost.
    bool two_group_tpl = false;
    // Superblock width in samples: 64, 128 or 256.
    uint16_t superblock_size = 128;
    // Coding tools the sequence header turns on. A tool that is off here is off for every
    // picture, whatever the picture features say.
    bool screen_fsc = false; // forward skip coding in screen sequences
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
    int hierarchical_levels = 0; // 0 uses the preset's structure.
};

// Feature levels of one picture. 0 turns a tool off; a higher level searches more.
struct PictureFeatures {
    // 0 none, 1 the 3-way types, 2 the 4-way types, only where the sequence turns them on.
    uint8_t ext_partition_level = 0;
    // 0: quadtree only below 128. 1-4: a rectangle may be coded whole; the thinner split is
    // tried never, one level below a square, two levels, or at every level.
    uint8_t rect_partition_level = 1;
    // 1: stop trying partitions of a block once PARTITION_NONE codes no coefficient.
    uint8_t partition_early_exit = 0;
    // 0 any cost; 1 to 3 at most about 8, 4 or 2 bits per sample at the search's lambda
    // (avm-enc partition_search_breakout, with `partition_early_exit`), and an inter skip that
    // leaves a large error is no reason to stop splitting.
    uint8_t partition_exit_cost = 0;
    // Levels 1 to 3 abandon a partition if the running cost before the last child reaches
    // 7/8, 3/4 or 5/8 of the best whole partition (SVT-AV1 early_exit_th). Level 0 disables it.
    uint8_t partition_child_exit = 0;
    // 0 no prediction; 1 to 3 predict an aligned square of an inter picture whole where its
    // squared SAD per sample is at most 1, 2 or 4 times the squared error a bit is worth at the
    // search's lambda.
    uint8_t partition_depth_prediction = 0;
    // The depths searched around the predicted sides (SVT-AV1's depth refinement), as levels
    // below the finest and above the coarsest side predicted over the block: 0 every depth;
    // 1 two below and two above; 2 one below and two above; 3 one below and one above; 4 one
    // below and none above.
    uint8_t partition_depth_window = 0;
    // 1 to 3 narrow inter square depths by motion error reduction, vector
    // disagreement and nearby block sizes. High whole-block cost reopens the split.
    // 4 also stops on cheap, sparse intra blocks and uses motion-projected
    // partition sizes to limit subdivision of textured 16 and 32 inter squares.
    uint8_t partition_refinement = 0;
    // PARTITION_NONE skipped for a square of 32x32 or more whose left and above neighbours are
    // much smaller (avm-enc's adaptive partition search order, SVT-AV1's s_depth): 0 off; 1
    // both at most a quarter of its side; 2 both at most half of it; 3 either at most half.
    uint8_t partition_none_skip = 0;
    // 0 off; 1 to 3, in inter pictures, code a rectangle whole only where the aligned squares
    // that tile it match one reference within 2, 1 or 0 full samples while the quadrants of its
    // square do not, try a rectangular split only for such a rectangle, and split a square only
    // toward one (HORZ when none does).
    uint8_t partition_rect_motion = 0;
    // Use the measured matches of halves of 32 and 64 squares. 1 admits a split
    // with a clear advantage. 2 focuses on boundaries seen in lookahead and
    // drops the competing direction on strong evidence.
    uint8_t partition_evidence = 0;
    // 1 seeds translations and narrows inter search for close matches with a history
    // of skip. 2 also tests a single displacement before hierarchical motion search.
    uint8_t temporal_reuse = 0;
    // 0 off; from 1 end the search after PARTITION_NONE of a block at least 32 wide and high
    // when the partition model (avm-enc partition MLP) scores NONE ahead of every other
    // partition by `level - 1` eighths of a logit, with separate intra and inter ladders.
    uint8_t partition_none_stop = 0;
    // The partition model's threshold (Codec/learned_partition.hpp): 0 does not ask it, and a
    // higher level leaves out partitions that are more likely to win.
    uint8_t partition_model = 0;
    // What answers where `partition_model` asks. 0: the integer model, one partition at a time.
    // From 1: the joint net of the picture's kind (Codec/partition_net.hpp), for which the
    // levels of `partition_model` are masses (`partition_net_mass`). 1 asks it beside the
    // preset's rules. 2 asks it in place of two of them: the stop after a PARTITION_NONE
    // without coefficients (`partition_early_exit`) and the choice of rectangles by motion
    // (`partition_rect_motion`). 3 also in place of the choice of shapes by the luma gradient
    // (`partition_shape_pruning`) and of the depth bounds (`partition_refinement` up to 3).
    // The nets were not fitted on screen content: on its inter pictures none is asked, and
    // the preset's rules stand alone.
    uint8_t partition_net = 0;

    // Blocks with a side of 128: 1 tries them, 2 forces them wherever legal.
    uint8_t large_blocks = 0;
    // Try secondary transforms on the winning primary only, above an EOB threshold.
    uint8_t ist_group_pruning = 0;
    // Stop on a sparse 16x16 leaf with similar reconstruction errors in all quadrants.
    uint8_t partition_flat_exit = 0;
    // Drop references far behind the best pre-search SAD before full motion search.
    uint8_t ref_sad_pruning = 0;
    // 1 prunes competing splits on a strong gradient. 2 chooses one direction and
    // limits rectangular leaves. 3 chooses one direction below 128 without cutting
    // rectangular leaves or thin splits beyond level 1.
    uint8_t partition_shape_pruning = 0;
    // End type search before refinement if even the best rounding is far beyond the bound.
    uint8_t tx_bound_pruning = 0;
    // Tighten the SATD shortlist by rank, then the plain-transform shortlist by RD cost.
    uint8_t intra_rank_pruning = 0;
    // Intra prediction rate weight: 0 unscaled, 1 matches inter SATD, 2 uses 8x SATD
    // rate weight. Both levels use 2x for SAD on blocks with a four-sample side.
    uint8_t intra_rank_level = 0;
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
    // 1: try inter candidates before intra modes, so the intra search is bounded by the best
    // inter cost, which also competes in the plain-transform stage. Levels 2 and 3 first
    // require a luma prediction cost within 50% or 30% of the best inter prediction cost.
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
    // 1: match the rate weight to the prediction metric and tighten the
    // exact margin when the leading mode can code a residual.
    uint8_t inter_rank_level = 0;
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
    // 0 the fixed list of `tx_type_level`; from 1, for inter and for intra blocks whose sides
    // are both at most 16, DCT_DCT and that many other types from AVM's transform type networks,
    // never more than the fixed list, and a larger transform keeps the fixed list.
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
    // Whole-block TCQ starts at a quarter step at level 0 or a half step from level 1.
    // Level 2 also skips refinement of a winning all-zero rounding.
    uint8_t tcq_start_pruning = 0;
    // 1: when there is one transform and no margin test, let the trellis choose
    // between its levels, rounding and zero before reconstructing the block.
    uint8_t single_tx_trellis = 0;
    // Motion estimation ahead of mode decision (Codec/motion_estimation.hpp): 0 none (intra
    // pictures), otherwise search the aligned blocks around the best `motion_search_level`
    // centres from the hierarchical search.
    uint8_t motion_search_level = 1;
    // Base full-sample radius, before motion_window_reduction in open-loop search.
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
    // NEWMV refines around each unless single_new_mv combines the searches.
    uint8_t inter_predictor_count = 2;
    // Inter candidates that reach the exact stage (transform search on the residual) after
    // the prediction-cost stage; 255 for all.
    uint8_t inter_exact_count = 3;
    // Pairs of the ranked references the inter search tries as compounds (the plain average);
    // 0 turns reference_select off.
    uint8_t inter_compound_count = 2;
    // Joint vector search: 0 none, 1 the best NEW_NEWMV within 10% of the best candidate,
    // 2 the best two within 25% including NEW_NEARMV and NEAR_NEWMV. Both levels search
    // only the better list of a competitive pair. Level 3 tries every eligible candidate,
    // alternating the two new vectors for up to two rounds.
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
    // The decoder re-searches a compound's vectors a 16x16 tile at a time where the two
    // references lie at equal distances on either side of the frame: 0 none; 1 NEAR_NEARMV
    // only, which the syntax refines without a flag; 2 also the best compound with a new vector
    // within 10% of the best candidate; 3 every such compound.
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
    // 0 to 3 are EIGHTTAP, EIGHTTAP_SMOOTH, EIGHTTAP_SHARP, BILINEAR; from 4,
    // `choose_interpolation_filter` picks EIGHTTAP or EIGHTTAP_SHARP by motion-compensated error
    // on every fourth 64x64 of every fourth row at 4, every second of every second row at 5, and
    // every area at 6.
    uint8_t inter_frame_filter = 0;
    // 0 the reference the decoder derives; 1 the cheaper of that and the decoder's second choice
    // by tile bytes; 2 the cheapest of every inter reference; 3 the best other inter reference
    // even where the derived one is cheaper, so tests can reach the signalled header, and each
    // candidate costs one more pass of the tile writer.
    uint8_t primary_ref_search = 0;
    // The search of DfDeltaQ (`preset_deblock_plan` in Codec/filter_search.hpp): 0 the
    // configured offsets, 1 to 4 a search on more pictures, rows and offsets.
    uint8_t deblock_level = 0;
    // The search of the CDEF strengths (`preset_cdef_plan`): 0 the configured strengths, 1 to 5
    // a search over more strengths.
    uint8_t cdef_level = 0;
    // 1 measures one 8x8 block in four in that search, whatever the level's own share.
    uint8_t cdef_sampling = 0;
    // CCSO search. 1 uses axial edges on references, 2 adds diagonals, 3 all supports.
    uint8_t ccso_level = 0;
    // Wiener search. 1 samples one pixel per 4x4 on references with one class.
    // 2 and 3 use all samples with up to four and sixteen classes respectively.
    uint8_t restoration_level = 0;
    // GDF search. 1 uses two quantizer classes on references, 2 uses all four.
    uint8_t gdf_level = 0;
    // Narrow the finer hierarchical steps and halve the final open-loop radius.
    uint8_t motion_window_reduction = 0;
    // 1 adds a shared integer scroll vector from each available lookahead source.
    uint8_t screen_scroll = 0;
    // 1 uses the second of two predictors as a start for one NEWMV search per reference.
    uint8_t single_new_mv = 0;
    // 1 skips intra behind a cheap inter skip. 2 also applies the inter margin to each luma mode.
    uint8_t intra_inter_pruning = 0;
    // After the first inter trial, defer splits and extra types to the winner.
    uint8_t inter_tx_refinement = 0;
    // Spend more bits in superblocks with less change between consecutive sources.
    uint8_t temporal_aq = 0;
    // The temporal filter's vectors: 0 full samples, 1 half, 2 quarter, 3 eighth.
    uint8_t filter_mv_precision = 3;
    // The most neighbours the temporal filter blends into a picture, nearest first.
    uint8_t filter_neighbours = 6;

    friend constexpr bool operator==(PictureFeatures const&, PictureFeatures const&) = default;
};

// A level set by hand in place of the preset's, in the pictures it names.
enum class FeaturePictures : uint8_t {
    All,
    Intra,
    Inter,
    // Inter pictures of temporal layers 0 and 1, and those of the layers above.
    Low,
    High,
};

struct FeatureOverride {
    uint8_t PictureFeatures::* field = nullptr;
    uint8_t level = 0;
    FeaturePictures pictures = FeaturePictures::All;

    friend constexpr bool operator==(FeatureOverride const&, FeatureOverride const&) = default;
};

// The most overrides a configuration carries.
inline constexpr size_t max_feature_overrides = 32;

struct FeatureOption {
    std::string_view name;
    uint8_t PictureFeatures::* field;
    uint8_t maximum;
};

[[nodiscard]] std::span<FeatureOption const> feature_options();
[[nodiscard]] bool valid_feature_override(FeatureOverride const& value);

// An override as text: `name=level` or `name@pictures=level` with `intra`, `inter`, `low` (inter
// pictures of temporal layers 0 and 1) or `high` (the layers above), where `name` is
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
