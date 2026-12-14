#include "Codec/speed_features.hpp"

#include <algorithm>
#include <array>
#include <charconv>

namespace nyav2 {

namespace {

template<typename T>
using Ladder = std::array<T, max_preset + 1>;

// clang-format off
//                                              0    1    2    3    4    5    6    7    8    9   10   11   12   13
constexpr Ladder<uint8_t> hierarchical_levels_ladder{  6,   6,   6,   6,   5,   5,   5,   5,   5,   4,   4,   4,   4,   4};
constexpr Ladder<uint8_t> lookahead_ladder{           48,  48,  40,  40,  32,  32,  24,  16,  16,   8,   8,   8,   0,   0};
constexpr Ladder<uint8_t> two_group_tpl_ladder{       0,   0,   0,   0,   0,   0,   1,   1,   1,   0,   0,   0,   0,   0};
constexpr Ladder<uint16_t> superblock_size_ladder{   256, 256, 256, 256, 256, 128, 128, 128, 128,  64,  64,  64,  64,  64};
constexpr Ladder<uint8_t> ext_partitions_ladder{       1,   1,   1,   1,   1,   1,   0,   0,   0,   0,   0,   0,   0,   0};
constexpr Ladder<uint8_t> uneven_4way_ladder{          1,   1,   1,   1,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0};
constexpr Ladder<uint8_t> chroma_from_luma_ladder{     1,   1,   1,   1,   1,   1,   1,   1,   1,   1,   1,   1,   1,   0};
constexpr Ladder<uint8_t> ref_mv_bank_ladder{          0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0};
constexpr Ladder<uint8_t> chroma_tx_types_ladder{      0,   0,   0,   0,   0,   0,   1,   0,   0,   0,   0,   0,   0,   0};

constexpr Ladder<uint8_t> ext_partition_ladder{        2,   2,   2,   2,   1,   1,   0,   0,   0,   0,   0,   0,   0,   0};
constexpr Ladder<uint8_t> rect_partition_ladder{       4,   4,   4,   3,   3,   3,   2,   2,   2,   2,   1,   1,   1,   1};
constexpr Ladder<uint8_t> partition_exit_ladder{       0,   0,   0,   0,   0,   0,   1,   1,   1,   1,   1,   1,   1,   1};
constexpr Ladder<uint8_t> exit_cost_ladder{            0,   0,   0,   0,   0,   0,   3,   3,   3,   3,   3,   3,   3,   3};
constexpr Ladder<uint8_t> child_exit_ladder{           0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   3};
constexpr Ladder<uint8_t> depth_prediction_ladder{     0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   3,   3};
constexpr Ladder<uint8_t> depth_window_ladder{         0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   4,   4};
constexpr Ladder<uint8_t> none_skip_ladder{            0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   3};
constexpr Ladder<uint8_t> rect_motion_ladder{          0,   0,   0,   0,   0,   0,   0,   0,   1,   1,   1,   1,   1,   1};
constexpr Ladder<uint8_t> partition_evidence_ladder{  0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0};
constexpr Ladder<uint8_t> temporal_reuse_ladder{    0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0};
constexpr Ladder<uint8_t> large_blocks_ladder{         0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0};
constexpr Ladder<uint8_t> ist_group_pruning_ladder{    0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0};
constexpr Ladder<uint8_t> partition_flat_exit_ladder{  0,   0,   0,   0,   0,   0,   2,   0,   0,   2,   2,   1,   1,   1};
constexpr Ladder<uint8_t> ref_sad_pruning_ladder{      0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0};
constexpr Ladder<uint8_t> shape_pruning_ladder{        0,   0,   0,   0,   0,   0,   1,   1,   1,   1,   1,   1,   1,   1};
constexpr Ladder<uint8_t> tx_bound_pruning_ladder{     0,   0,   0,   0,   0,   0,   1,   1,   1,   1,   1,   0,   0,   0};
constexpr Ladder<uint8_t> intra_rank_pruning_ladder{   0,   0,   0,   0,   0,   0,   2,   0,   0,   2,   2,   0,   0,   0};
constexpr Ladder<uint8_t> none_stop_ladder{            0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   1};
constexpr Ladder<uint8_t> inter_pic_none_stop_ladder{  0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0};
// The joint nets (Codec/partition_net.hpp) from preset 6 on, in place of the stop after a
// PARTITION_NONE without coefficients and of the rectangles by motion, and on inter pictures
// also of the shape pruning and the depth bounds. `partition_model` is then the mass they keep:
// the likeliest partition alone on inter pictures, more on intra pictures, where an error
// reaches every picture that follows.
constexpr Ladder<uint8_t> partition_model_ladder{      0,   0,   0,   0,   0,   0,  12,  12,  12,  12,  12,  12,  12,  12};
constexpr Ladder<uint8_t> inter_pic_partition_model_ladder{0, 0,   0,   0,   0,   0,  16,  16,  16,  16,  16,  16,  16,  16};
constexpr Ladder<uint8_t> partition_net_ladder{        0,   0,   0,   0,   0,   0,   2,   2,   2,   2,   2,   2,   2,   2};
constexpr Ladder<uint8_t> inter_pic_partition_net_ladder{0, 0,   0,   0,   0,   0,   3,   3,   3,   3,   3,   3,   3,   3};
constexpr Ladder<uint8_t> angle_delta_ladder{          2,   2,   2,   2,   2,   1,   1,   1,   1,   0,   0,   0,   0,   0};
constexpr Ladder<uint8_t> gradient_pruning_ladder{     0,   0,   0,   1,   1,   1,   1,   2,   2,   2,   2,   3,   3,   3};
constexpr Ladder<uint8_t> luma_exact_ladder{         255, 255,  16,  12,  10,   8,   6,   4,   4,   3,   3,   2,   2,   1};
constexpr Ladder<uint8_t> luma_refine_ladder{        255, 255,   6,   4,   3,   3,   2,   2,   2,   1,   1,   1,   1,   1};
constexpr Ladder<uint8_t> chroma_level_ladder{         2,   2,   2,   2,   2,   1,   1,   1,   1,   0,   0,   0,   0,   0};
constexpr Ladder<uint8_t> chroma_exact_ladder{       255, 255, 255,   6,   5,   4,   3,   2,   2,   2,   2,   1,   1,   1};
constexpr Ladder<uint8_t> cfl_ladder{                  3,   3,   3,   2,   2,   2,   2,   1,   1,   1,   1,   1,   1,   1};
constexpr Ladder<uint8_t> cfl_exact_ladder{          255, 255,   8,   6,   4,   4,   3,   2,   2,   2,   2,   1,   1,   1};
constexpr Ladder<uint8_t> dip_ladder{                  2,   2,   2,   2,   2,   2,   1,   1,   1,   1,   1,   1,   1,   1};
constexpr Ladder<uint8_t> mrl_ladder{                  2,   2,   2,   2,   2,   2,   1,   1,   1,   1,   1,   1,   1,   1};
constexpr Ladder<uint8_t> ist_ladder{                  3,   3,   3,   2,   2,   2,   2,   1,   1,   1,   1,   1,   1,   1};
constexpr Ladder<uint8_t> mhccp_ladder{                2,   2,   2,   2,   2,   2,   2,   2,   2,   1,   1,   1,   1,   1};
// Preset 8 keeps searching below sparse 16x16 blocks on key pictures.
constexpr Ladder<uint8_t> inter_pic_flat_exit_ladder{     0,   0,   0,   0,   0,   0,   2,   2,   2,   2,   2,   1,   1,   1};
constexpr Ladder<uint8_t> inter_pic_angle_delta_ladder{   2,   2,   2,   2,   2,   1,   1,   0,   0,   0,   0,   0,   0,   0};
constexpr Ladder<uint8_t> inter_pic_luma_exact_ladder{  255, 255,  16,  12,  10,   8,   6,   4,   4,   3,   3,   2,   2,   1};
constexpr Ladder<uint8_t> inter_pic_luma_refine_ladder{ 255, 255,   6,   4,   3,   3,   2,   1,   1,   1,   1,   1,   1,   1};
constexpr Ladder<uint8_t> inter_pic_chroma_level_ladder{  2,   2,   2,   2,   2,   1,   1,   0,   0,   0,   0,   0,   0,   0};
constexpr Ladder<uint8_t> inter_pic_chroma_exact_ladder{255, 255, 255,   6,   5,   4,   3,   1,   1,   1,   1,   1,   1,   1};
constexpr Ladder<uint8_t> inter_pic_cfl_exact_ladder{   255, 255,   8,   6,   4,   4,   3,   1,   1,   1,   1,   1,   1,   1};
constexpr Ladder<uint8_t> intra_after_inter_ladder{       0,   0,   0,   0,   1,   1,   2,   3,   3,   3,   3,   3,   3,   3};
constexpr Ladder<uint8_t> intra_mode_reduction_ladder{    0,   0,   0,   0,   0,   0,   0,   1,   1,   1,   1,   1,   1,   1};
constexpr Ladder<uint8_t> intra_refine_margin_ladder{   255, 255, 255, 255, 255, 255, 255,  10,  10,  10,  10,  10,  10,  10};
constexpr Ladder<uint8_t> inter_exact_margin_ladder{    255, 255, 255, 255, 255, 255, 255,  30,  30,  30,  30,  30,  30,  30};
constexpr Ladder<uint8_t> cctx_level_ladder{           0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0};
constexpr Ladder<uint8_t> inter_ist_level_ladder{      0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0};
constexpr Ladder<uint8_t> inter_tx_part_ladder{        1,   1,   1,   1,   1,   1,   1,   1,   1,   0,   0,   0,   0,   0};
constexpr Ladder<uint8_t> tx_partition_ladder{         3,   3,   3,   2,   2,   2,   1,   1,   1,   0,   0,   0,   0,   0};
constexpr Ladder<uint8_t> tx_type_ladder{              3,   3,   3,   3,   2,   2,   2,   1,   1,   1,   1,   0,   0,   0};
constexpr Ladder<uint8_t> tx_type_net_inter_ladder{    0,   0,   0,   0,   1,   1,   1,   0,   0,   0,   0,   0,   0,   0};
constexpr Ladder<uint8_t> tx_type_net_intra_ladder{    0,   0,   0,   0,   1,   1,   1,   0,   0,   0,   0,   0,   0,   0};
constexpr Ladder<uint8_t> tx_type_exit_ladder{         0,   0,   0,   0,   1,   1,   1,   1,   1,   1,   1,   1,   1,   1};
constexpr Ladder<uint8_t> tx_type_trellis_ladder{    255, 255, 255,   4,   2,   2,   2,   1,   1,   1,   1,   1,   1,   1};
constexpr Ladder<uint8_t> quantizer_ladder{            3,   3,   3,   3,   1,   1,   1,   1,   1,   1,   1,   1,   1,   1};
constexpr Ladder<uint8_t> tcq_start_pruning_ladder{    0,   0,   0,   0,   0,   0,   1,   2,   2,   2,   2,   2,   2,   2};
constexpr Ladder<uint8_t> single_tx_trellis_ladder{    0,   0,   0,   0,   0,   0,   0,   1,   1,   1,   1,   1,   1,   1};
constexpr Ladder<uint8_t> motion_search_ladder{        4,   4,   4,   3,   3,   3,   3,   2,   2,   2,   2,   2,   2,   2};
constexpr Ladder<uint8_t> motion_radius_ladder{       24,  24,  16,  16,  16,  12,   8,   4,   4,   4,   4,   4,   4,   4};
constexpr Ladder<uint8_t> subpel_search_ladder{        0,   0,   0,   0,   0,   0,   3,   3,   3,   3,   3,   3,   3,   3};
constexpr Ladder<uint8_t> inter_refs_ladder{           7,   7,   7,   5,   4,   4,   3,   3,   3,   2,   2,   2,   2,   2};
constexpr Ladder<uint8_t> inter_predictors_ladder{     4,   4,   4,   3,   3,   3,   2,   2,   2,   2,   2,   1,   1,   1};
constexpr Ladder<uint8_t> inter_exact_ladder{        255, 255,  12,   8,   6,   5,   4,   3,   3,   3,   2,   2,   2,   1};
constexpr Ladder<uint8_t> inter_compound_ladder{     10,  10,   8,   6,   4,   3,   3,   2,   2,   1,   1,   1,   1,   1};
constexpr Ladder<uint8_t> inter_joint_search_ladder{   0,   0,   0,   0,   0,   0,   2,   2,   2,   0,   0,   0,   0,   0};
constexpr Ladder<uint8_t> inter_cwp_ladder{            0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0};
constexpr Ladder<uint8_t> inter_wedge_ladder{          0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0};
constexpr Ladder<uint8_t> inter_refinemv_ladder{       0,   0,   0,   0,   0,   0,   2,   0,   0,   0,   0,   0,   0,   0};
constexpr Ladder<uint8_t> inter_skip_mode_ladder{      1,   1,   1,   1,   1,   1,   1,   1,   1,   1,   1,   1,   1,   1};
constexpr Ladder<uint8_t> inter_ref_frame_mvs_ladder{  1,   1,   1,   1,   1,   1,   1,   1,   1,   1,   1,   1,   1,   1};
constexpr Ladder<uint8_t> inter_frame_filter_ladder{  0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0};
constexpr Ladder<uint8_t> primary_ref_search_ladder{  0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0};
constexpr Ladder<uint8_t> inter_precision_ladder{      3,   3,   3,   3,   3,   3,   3,   2,   2,   2,   2,   2,   2,   2};
constexpr Ladder<uint8_t> inter_rank_ladder{           0,   0,   0,   0,   0,   0,   1,   1,   1,   1,   1,   1,   1,   1};
constexpr Ladder<uint8_t> deblock_ladder{              0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0};
constexpr Ladder<uint8_t> cdef_ladder{                 1,   1,   1,   1,   1,   1,   1,   1,   1,   1,   1,   1,   1,   1};
constexpr Ladder<uint8_t> cdef_sampling_ladder{        0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0};
constexpr Ladder<uint8_t> ccso_ladder{                 0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0};
constexpr Ladder<uint8_t> restoration_ladder{          0,   0,   0,   0,   0,   0,   0,   1,   1,   0,   0,   0,   0,   0};
constexpr Ladder<uint8_t> gdf_ladder{                  0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0};
constexpr Ladder<uint8_t> narrow_motion_ladder{        0,   0,   0,   0,   0,   0,   1,   1,   1,   1,   1,   1,   1,   1};
constexpr Ladder<uint8_t> screen_fsc_ladder{          1,   1,   1,   1,   1,   1,   1,   1,   1,   1,   1,   1,   1,   1};
constexpr Ladder<uint8_t> screen_scroll_ladder{       1,   1,   1,   1,   1,   1,   1,   1,   1,   1,   1,   1,   1,   0};
// Subtracted from the search levels of pictures no other picture refers to, because their
// quality does not propagate.
constexpr Ladder<uint8_t> fast_picture_drop_ladder{    0,   0,   0,   1,   1,   1,   1,   1,   1,   1,   1,   1,   1,   1};
constexpr Ladder<uint8_t> two_refs_top_layers_ladder{  0,   0,   0,   0,   0,   0,   2,   2,   2,   0,   0,   0,   0,   0};
constexpr Ladder<uint8_t> partition_refinement_ladder{ 0,   0,   0,   0,   0,   0,   3,   3,   3,   3,   3,   3,   0,   0};
constexpr Ladder<uint8_t> intra_rank_ladder{           0,   0,   0,   0,   0,   0,   2,   2,   2,   2,   2,   2,   2,   2};
constexpr Ladder<uint8_t> intra_pic_rank_pruning_ladder{0,   0,   0,   0,   0,   0,   2,   2,   2,   2,   2,   0,   0,   0};
constexpr Ladder<uint8_t> single_new_mv_ladder{        0,   0,   0,   0,   0,   0,   1,   1,   1,   1,   1,   1,   1,   1};
constexpr Ladder<uint8_t> intra_inter_pruning_ladder{  0,   0,   0,   0,   0,   0,   2,   2,   2,   2,   2,   2,   2,   2};
constexpr Ladder<uint8_t> intra_pic_shape_ladder{      0,   0,   0,   0,   0,   0,   1,   1,   1,   3,   3,   3,   3,   3};
constexpr Ladder<uint8_t> inter_tx_refinement_ladder{  0,   0,   0,   0,   0,   0,   1,   1,   1,   1,   1,   1,   1,   1};
constexpr Ladder<uint8_t> temporal_aq_ladder{          0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0};
constexpr Ladder<uint8_t> filter_mv_precision_ladder{  3,   3,   3,   3,   3,   3,   3,   3,   3,   3,   3,   3,   3,   3};
constexpr Ladder<uint8_t> filter_neighbours_ladder{    6,   6,   6,   6,   6,   6,   6,   6,   6,   6,   6,   6,   6,   6};
// clang-format on

[[nodiscard]] bool in_top_layers(PictureTraits traits, size_t preset, uint8_t count) {
    int const levels = traits.hierarchical_levels != 0 ? traits.hierarchical_levels
                                                       : hierarchical_levels_ladder[preset];
    int const layer = traits.temporal_layer;
    return layer != 0 && layer < levels && layer >= levels - count;
}

[[nodiscard]] uint8_t lowered(uint8_t level, uint8_t drop, uint8_t floor) {
    return static_cast<uint8_t>(std::max<int>(level - drop, floor));
}

[[nodiscard]] bool applies_to(FeaturePictures pictures, PictureTraits traits) {
    switch (pictures) {
    case FeaturePictures::All:
        return true;
    case FeaturePictures::Intra:
        return traits.is_intra;
    case FeaturePictures::Inter:
        return !traits.is_intra;
    case FeaturePictures::Low:
        return !traits.is_intra && traits.temporal_layer <= 1;
    case FeaturePictures::High:
        return !traits.is_intra && traits.temporal_layer > 1;
    }
    return false;
}

constexpr auto settable = std::to_array<FeatureOption>({
    {.name = "ccso_level", .field = &PictureFeatures::ccso_level, .maximum = 3},
    {.name = "cdef_level", .field = &PictureFeatures::cdef_level, .maximum = 5},
    {.name = "cdef_sampling", .field = &PictureFeatures::cdef_sampling, .maximum = 1},
    {.name = "deblock_level", .field = &PictureFeatures::deblock_level, .maximum = 4},
    {.name = "gdf_level", .field = &PictureFeatures::gdf_level, .maximum = 2},
    {.name = "restoration_level", .field = &PictureFeatures::restoration_level, .maximum = 3},
    {.name = "inter_cwp_level", .field = &PictureFeatures::inter_cwp_level, .maximum = 3},
    {.name = "inter_wedge_level", .field = &PictureFeatures::inter_wedge_level, .maximum = 3},
    {.name = "inter_refinemv_level", .field = &PictureFeatures::inter_refinemv_level, .maximum = 3},
    {.name = "inter_joint_search", .field = &PictureFeatures::inter_joint_search, .maximum = 3},
    {.name = "inter_frame_filter", .field = &PictureFeatures::inter_frame_filter, .maximum = 6},
    {.name = "intra_dip_level", .field = &PictureFeatures::intra_dip_level, .maximum = 2},
    {.name = "intra_mrl_level", .field = &PictureFeatures::intra_mrl_level, .maximum = 2},
    {.name = "intra_rank_pruning", .field = &PictureFeatures::intra_rank_pruning, .maximum = 2},
    {.name = "tx_bound_pruning", .field = &PictureFeatures::tx_bound_pruning, .maximum = 2},
    {
        .name = "partition_shape_pruning",
        .field = &PictureFeatures::partition_shape_pruning,
        .maximum = 3,
    },
    {.name = "ref_sad_pruning", .field = &PictureFeatures::ref_sad_pruning, .maximum = 2},
    {.name = "partition_evidence", .field = &PictureFeatures::partition_evidence, .maximum = 2},
    {.name = "temporal_reuse", .field = &PictureFeatures::temporal_reuse, .maximum = 2},
    {.name = "partition_refinement", .field = &PictureFeatures::partition_refinement, .maximum = 4},
    {.name = "partition_flat_exit", .field = &PictureFeatures::partition_flat_exit, .maximum = 2},
    {.name = "ist_group_pruning", .field = &PictureFeatures::ist_group_pruning, .maximum = 2},
    {.name = "large_blocks", .field = &PictureFeatures::large_blocks, .maximum = 2},
    {.name = "partition_none_stop", .field = &PictureFeatures::partition_none_stop, .maximum = 255},
    {.name = "partition_model", .field = &PictureFeatures::partition_model, .maximum = 16},
    {.name = "partition_net", .field = &PictureFeatures::partition_net, .maximum = 3},
    {.name = "primary_ref_search", .field = &PictureFeatures::primary_ref_search, .maximum = 3},
    {.name = "subpel_search_level", .field = &PictureFeatures::subpel_search_level, .maximum = 3},
    {.name = "cctx_level", .field = &PictureFeatures::cctx_level, .maximum = 2},
    {.name = "inter_ist_level", .field = &PictureFeatures::inter_ist_level, .maximum = 1},
    {
        .name = "inter_tx_partition_level",
        .field = &PictureFeatures::inter_tx_partition_level,
        .maximum = 3,
    },
    {.name = "tx_type_level", .field = &PictureFeatures::tx_type_level, .maximum = 3},
    {.name = "tx_type_net_inter", .field = &PictureFeatures::tx_type_net_inter, .maximum = 255},
    {.name = "tx_type_net_intra", .field = &PictureFeatures::tx_type_net_intra, .maximum = 255},
    {.name = "intra_rank_level", .field = &PictureFeatures::intra_rank_level, .maximum = 2},
    {.name = "screen_scroll", .field = &PictureFeatures::screen_scroll, .maximum = 1},
    {.name = "tcq_start_pruning", .field = &PictureFeatures::tcq_start_pruning, .maximum = 2},
    {.name = "inter_rank_level", .field = &PictureFeatures::inter_rank_level, .maximum = 1},
    {
        .name = "motion_window_reduction",
        .field = &PictureFeatures::motion_window_reduction,
        .maximum = 1,
    },
    {.name = "single_new_mv", .field = &PictureFeatures::single_new_mv, .maximum = 1},
    {.name = "intra_inter_pruning", .field = &PictureFeatures::intra_inter_pruning, .maximum = 2},
    {.name = "single_tx_trellis", .field = &PictureFeatures::single_tx_trellis, .maximum = 1},
    {.name = "inter_tx_refinement", .field = &PictureFeatures::inter_tx_refinement, .maximum = 1},
    {.name = "temporal_aq", .field = &PictureFeatures::temporal_aq, .maximum = 1},
    {.name = "filter_mv_precision", .field = &PictureFeatures::filter_mv_precision, .maximum = 3},
    {.name = "filter_neighbours", .field = &PictureFeatures::filter_neighbours, .maximum = 6},
    {.name = "inter_ref_frame_mvs", .field = &PictureFeatures::inter_ref_frame_mvs, .maximum = 1},
    {.name = "rect_partition_level", .field = &PictureFeatures::rect_partition_level, .maximum = 4},
    {
        .name = "partition_rect_motion",
        .field = &PictureFeatures::partition_rect_motion,
        .maximum = 3,
    },
    {.name = "partition_child_exit", .field = &PictureFeatures::partition_child_exit, .maximum = 3},
    {
        .name = "partition_depth_prediction",
        .field = &PictureFeatures::partition_depth_prediction,
        .maximum = 3,
    },
    {
        .name = "partition_depth_window",
        .field = &PictureFeatures::partition_depth_window,
        .maximum = 4,
    },
    {.name = "partition_none_skip", .field = &PictureFeatures::partition_none_skip, .maximum = 3},
    {
        .name = "intra_angle_delta_level",
        .field = &PictureFeatures::intra_angle_delta_level,
        .maximum = 2,
    },
    {
        .name = "intra_gradient_pruning",
        .field = &PictureFeatures::intra_gradient_pruning,
        .maximum = 3,
    },
    {
        .name = "intra_luma_exact_count",
        .field = &PictureFeatures::intra_luma_exact_count,
        .maximum = 255,
    },
    {
        .name = "intra_luma_refine_count",
        .field = &PictureFeatures::intra_luma_refine_count,
        .maximum = 255,
    },
    {
        .name = "intra_chroma_exact_count",
        .field = &PictureFeatures::intra_chroma_exact_count,
        .maximum = 255,
    },
    {
        .name = "intra_cfl_exact_count",
        .field = &PictureFeatures::intra_cfl_exact_count,
        .maximum = 255,
    },
    {.name = "intra_after_inter", .field = &PictureFeatures::intra_after_inter, .maximum = 3},
    {.name = "intra_mode_reduction", .field = &PictureFeatures::intra_mode_reduction, .maximum = 2},
    {.name = "intra_refine_margin", .field = &PictureFeatures::intra_refine_margin, .maximum = 255},
    {.name = "inter_exact_margin", .field = &PictureFeatures::inter_exact_margin, .maximum = 255},
    {.name = "tx_partition_level", .field = &PictureFeatures::tx_partition_level, .maximum = 3},
    {
        .name = "tx_type_trellis_count",
        .field = &PictureFeatures::tx_type_trellis_count,
        .maximum = 255,
    },
    {.name = "motion_search_level", .field = &PictureFeatures::motion_search_level, .maximum = 4},
    {
        .name = "motion_search_radius",
        .field = &PictureFeatures::motion_search_radius,
        .maximum = 24,
    },
    {
        .name = "inter_reference_count",
        .field = &PictureFeatures::inter_reference_count,
        .maximum = 7,
    },
    {
        .name = "inter_predictor_count",
        .field = &PictureFeatures::inter_predictor_count,
        .maximum = 4,
    },
    {.name = "inter_exact_count", .field = &PictureFeatures::inter_exact_count, .maximum = 255},
    {
        .name = "inter_compound_count",
        .field = &PictureFeatures::inter_compound_count,
        .maximum = 10,
    },
});

void reduce_non_reference_search(PictureFeatures& features, PictureTraits traits, uint8_t drop) {
    features.rect_partition_level = lowered(features.rect_partition_level, drop, 0);
    features.intra_angle_delta_level = lowered(features.intra_angle_delta_level, drop, 0);
    features.tx_partition_level = lowered(features.tx_partition_level, drop, 0);
    features.tx_type_level = lowered(features.tx_type_level, drop, 0);
    features.motion_search_level = lowered(features.motion_search_level, drop, 0);
    // An intra picture keeps its modes (nothing else can code its blocks), and so does an
    // inter picture whose preset does not reduce them.
    if (!traits.is_intra && features.intra_mode_reduction != 0) {
        features.intra_mode_reduction =
            static_cast<uint8_t>(std::min(features.intra_mode_reduction + drop, 2));
    }
}

// The levels of pictures that predict from other pictures.
void set_inter_picture_levels(PictureFeatures& features, PictureTraits traits, size_t p) {
    if (in_top_layers(traits, p, two_refs_top_layers_ladder[p])) {
        features.inter_reference_count = std::min<uint8_t>(features.inter_reference_count, 2);
    }
    if (features.restoration_level == 1 && traits.temporal_layer > 1) {
        features.restoration_level = 0;
    }
    features.partition_flat_exit = inter_pic_flat_exit_ladder[p];
    features.intra_angle_delta_level = inter_pic_angle_delta_ladder[p];
    features.intra_luma_exact_count = inter_pic_luma_exact_ladder[p];
    features.intra_luma_refine_count = inter_pic_luma_refine_ladder[p];
    features.intra_chroma_level = inter_pic_chroma_level_ladder[p];
    features.intra_chroma_exact_count = inter_pic_chroma_exact_ladder[p];
    features.intra_cfl_exact_count = inter_pic_cfl_exact_ladder[p];
    features.intra_after_inter = intra_after_inter_ladder[p];
    features.intra_rank_level = std::min<uint8_t>(features.intra_rank_level, 1);
    features.intra_mode_reduction = intra_mode_reduction_ladder[p];
    features.intra_refine_margin = intra_refine_margin_ladder[p];
    features.inter_exact_margin = inter_exact_margin_ladder[p];
    features.inter_rank_level = inter_rank_ladder[p];
    features.single_new_mv = single_new_mv_ladder[p];
    features.intra_inter_pruning = intra_inter_pruning_ladder[p];
    features.partition_none_stop = inter_pic_none_stop_ladder[p];
    features.partition_model = inter_pic_partition_model_ladder[p];
    features.partition_net = inter_pic_partition_net_ladder[p];
    features.inter_tx_refinement = inter_tx_refinement_ladder[p];
}

} // namespace

std::span<FeatureOption const> feature_options() {
    return settable;
}

bool valid_feature_override(FeatureOverride const& value) {
    auto const* const option = std::ranges::find(settable, value.field, &FeatureOption::field);
    return option != settable.end() && value.level <= option->maximum
           && value.pictures <= FeaturePictures::High;
}

std::optional<FeatureOverride> parse_feature_override(std::string_view text) {
    size_t const equals = text.find('=');
    if (equals == std::string_view::npos) {
        return std::nullopt;
    }
    std::string_view name = text.substr(0, equals);
    std::string_view const level = text.substr(equals + 1);
    FeatureOverride out;
    if (size_t const at = name.find('@'); at != std::string_view::npos) {
        std::string_view const pictures = name.substr(at + 1);
        if (pictures == "intra") {
            out.pictures = FeaturePictures::Intra;
        } else if (pictures == "inter") {
            out.pictures = FeaturePictures::Inter;
        } else if (pictures == "low") {
            out.pictures = FeaturePictures::Low;
        } else if (pictures == "high") {
            out.pictures = FeaturePictures::High;
        } else {
            return std::nullopt;
        }
        name = name.substr(0, at);
    }
    auto const* const option = std::ranges::find(settable, name, &FeatureOption::name);
    auto const [end, error] = std::from_chars(level.data(), level.data() + level.size(), out.level);
    if (option == settable.end() || error != std::errc{} || end != level.data() + level.size()
        || out.level > option->maximum) {
        return std::nullopt;
    }
    out.field = option->field;
    return out;
}

void apply_feature_overrides(
    std::span<FeatureOverride const> overrides,
    PictureTraits traits,
    PictureFeatures& features
) {
    for (FeatureOverride const& set : overrides) {
        if (applies_to(set.pictures, traits)) {
            features.*set.field = set.level;
        }
    }
}

SequenceFeatures derive_sequence_features(Preset preset) {
    auto const p = static_cast<size_t>(preset.value);
    return {
        .hierarchical_levels = hierarchical_levels_ladder[p],
        .lookahead = lookahead_ladder[p],
        .two_group_tpl = two_group_tpl_ladder[p] != 0,
        .superblock_size = superblock_size_ladder[p],
        .screen_fsc = screen_fsc_ladder[p] != 0,
        .ext_partitions = ext_partitions_ladder[p] != 0,
        .uneven_4way_partitions = ext_partitions_ladder[p] != 0 && uneven_4way_ladder[p] != 0,
        .intra_tools =
            {
                .cfl = chroma_from_luma_ladder[p] != 0,
                .mhccp = chroma_from_luma_ladder[p] != 0,
                .mrls = false,
                .ist = true,
            },
        .inter_tools =
            {
                .cwp = inter_cwp_ladder[p] != 0,
                .wedge = inter_wedge_ladder[p] != 0,
                .refinemv = inter_refinemv_ladder[p] != 0,
            },
        .derived_tools = {
            .ref_mv_bank = ref_mv_bank_ladder[p] != 0,
            .chroma_tx_types = chroma_tx_types_ladder[p] != 0,
        },
    };
}

PictureFeatures derive_picture_features(
    Preset preset,
    PictureTraits traits,
    IntraToolSet const& tools,
    InterToolSet const& inter_tools
) {
    auto const p = static_cast<size_t>(preset.value);
    PictureFeatures features{
        .ext_partition_level = ext_partition_ladder[p],
        .rect_partition_level = rect_partition_ladder[p],
        .partition_early_exit = partition_exit_ladder[p],
        .partition_exit_cost = exit_cost_ladder[p],
        .partition_child_exit = child_exit_ladder[p],
        .partition_depth_prediction = depth_prediction_ladder[p],
        .partition_depth_window = depth_window_ladder[p],
        .partition_refinement = partition_refinement_ladder[p],
        .partition_none_skip = none_skip_ladder[p],
        .partition_rect_motion = rect_motion_ladder[p],
        .partition_evidence = partition_evidence_ladder[p],
        .temporal_reuse = temporal_reuse_ladder[p],
        .partition_none_stop = none_stop_ladder[p],
        .partition_model = partition_model_ladder[p],
        .partition_net = partition_net_ladder[p],
        .large_blocks = large_blocks_ladder[p],
        .ist_group_pruning = ist_group_pruning_ladder[p],
        .partition_flat_exit = partition_flat_exit_ladder[p],
        .ref_sad_pruning = ref_sad_pruning_ladder[p],
        .partition_shape_pruning = shape_pruning_ladder[p],
        .tx_bound_pruning = tx_bound_pruning_ladder[p],
        .intra_rank_pruning = intra_rank_pruning_ladder[p],
        .intra_rank_level = intra_rank_ladder[p],
        .intra_angle_delta_level = angle_delta_ladder[p],
        .intra_gradient_pruning = gradient_pruning_ladder[p],
        .intra_luma_exact_count = luma_exact_ladder[p],
        .intra_luma_refine_count = luma_refine_ladder[p],
        .intra_chroma_level = chroma_level_ladder[p],
        .intra_chroma_exact_count = chroma_exact_ladder[p],
        .intra_cfl_level = cfl_ladder[p],
        .intra_cfl_exact_count = cfl_exact_ladder[p],
        .intra_mhccp_level = mhccp_ladder[p],
        .intra_dip_level = tools.dip ? dip_ladder[p] : uint8_t{0},
        .intra_mrl_level = mrl_ladder[p],
        .intra_ist_level = ist_ladder[p],
        .cctx_level = cctx_level_ladder[p],
        .inter_ist_level = inter_ist_level_ladder[p],
        .inter_tx_partition_level = inter_tx_part_ladder[p],
        .tx_partition_level = tx_partition_ladder[p],
        .tx_type_level = tx_type_ladder[p],
        .tx_type_net_inter = tx_type_net_inter_ladder[p],
        .tx_type_net_intra = tx_type_net_intra_ladder[p],
        .tx_type_early_exit = tx_type_exit_ladder[p],
        .tx_type_trellis_count = tx_type_trellis_ladder[p],
        .quantizer_level = quantizer_ladder[p],
        .tcq_start_pruning = tcq_start_pruning_ladder[p],
        .single_tx_trellis = single_tx_trellis_ladder[p],
        .motion_search_level = motion_search_ladder[p],
        .motion_search_radius = motion_radius_ladder[p],
        .subpel_search_level = subpel_search_ladder[p],
        .inter_reference_count = inter_refs_ladder[p],
        .inter_predictor_count = inter_predictors_ladder[p],
        .inter_exact_count = inter_exact_ladder[p],
        .inter_compound_count = inter_compound_ladder[p],
        .inter_joint_search = inter_joint_search_ladder[p],
        .inter_cwp_level = inter_cwp_ladder[p],
        .inter_wedge_level = inter_wedge_ladder[p],
        .inter_refinemv_level = inter_refinemv_ladder[p],
        .inter_intra = !traits.is_intra && inter_tools.inter_intra,
        .switchable_filter = !traits.is_intra && inter_tools.switchable_filter,
        .adaptive_mvd = !traits.is_intra && inter_tools.adaptive_mvd,
        .jmvd = !traits.is_intra && inter_tools.jmvd,
        .flex_mvres = !traits.is_intra && inter_tools.flex_mvres,
        .inter_skip_mode = inter_skip_mode_ladder[p],
        .inter_ref_frame_mvs = inter_ref_frame_mvs_ladder[p],
        .inter_mv_precision = inter_precision_ladder[p],
        .inter_frame_filter = inter_frame_filter_ladder[p],
        .primary_ref_search = primary_ref_search_ladder[p],
        .deblock_level = deblock_ladder[p],
        .cdef_level = cdef_ladder[p],
        .cdef_sampling = cdef_sampling_ladder[p],
        .ccso_level = ccso_ladder[p],
        .restoration_level = restoration_ladder[p],
        .gdf_level = gdf_ladder[p],
        .motion_window_reduction = narrow_motion_ladder[p],
        .screen_scroll = screen_scroll_ladder[p],
        .temporal_aq = temporal_aq_ladder[p],
        .filter_mv_precision = filter_mv_precision_ladder[p],
        .filter_neighbours = filter_neighbours_ladder[p],
    };
    if (ext_partitions_ladder[p] == 0) {
        features.ext_partition_level = 0;
    }
    features.intra_cfl_level = tools.cfl ? std::max<uint8_t>(features.intra_cfl_level, 1) : 0;
    features.intra_mhccp_level = tools.mhccp ? std::max<uint8_t>(features.intra_mhccp_level, 1) : 0;
    features.intra_mrl_level = tools.mrls ? std::max<uint8_t>(features.intra_mrl_level, 1) : 0;
    features.intra_ist_level = tools.ist ? std::max<uint8_t>(features.intra_ist_level, 1) : 0;
    features.inter_cwp_level = inter_tools.cwp ? std::max<uint8_t>(features.inter_cwp_level, 1) : 0;
    features.inter_wedge_level =
        inter_tools.wedge ? std::max<uint8_t>(features.inter_wedge_level, 1) : 0;
    features.inter_refinemv_level =
        inter_tools.refinemv ? std::max<uint8_t>(features.inter_refinemv_level, 1) : 0;
    if (!traits.is_intra) {
        set_inter_picture_levels(features, traits, p);
    }
    if (traits.is_intra) {
        features.intra_rank_pruning = intra_pic_rank_pruning_ladder[p];
        features.partition_shape_pruning = intra_pic_shape_ladder[p];
        features.motion_search_level = 0;
        features.inter_reference_count = 0;
        features.inter_compound_count = 0;
        features.inter_joint_search = 0;
        features.inter_cwp_level = 0;
        features.inter_wedge_level = 0;
        features.inter_refinemv_level = 0;
        features.inter_skip_mode = 0;
        features.inter_ref_frame_mvs = 0;
        features.inter_frame_filter = 0;
        features.primary_ref_search = 0;
        // The first blocks of an intra split predict its cost poorly, so the search does not
        // abandon on them.
        features.partition_child_exit = 0;
    }
    if (!traits.is_reference) {
        reduce_non_reference_search(features, traits, fast_picture_drop_ladder[p]);
    }
    return features;
}

} // namespace nyav2
