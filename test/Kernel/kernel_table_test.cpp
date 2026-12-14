#include "Dsp/hadamard.hpp"
#include "Kernel/dsp_variants.hpp"
#include "Kernel/filter_variants.hpp"
#include "Kernel/inter_variants.hpp"
#include "Kernel/intra_variants.hpp"
#include "Kernel/kernel_table.hpp"
#include "Kernel/level_map_rate_variants.hpp"
#include "Kernel/nn_variants.hpp"
#include "Kernel/quant_variants.hpp"
#include "Kernel/refinement_variants.hpp"
#include "Kernel/rounding_variants.hpp"
#include "Kernel/transform_variants.hpp"
#include "check.hpp"

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdlib>
#include <numeric>
#include <optional>
#include <print>
#include <random>
#include <span>
#include <string>
#include <string_view>
#include <type_traits>
#include <utility>
#include <vector>

namespace {

using nyav2::BitDepth;
using nyav2::ConstPlaneView;
using nyav2::ConstResidualView;
using nyav2::CpuArch;
using nyav2::CpuDescription;
using nyav2::CpuFeature;
using nyav2::CpuLevel;
using nyav2::CpuLevelInfo;
using nyav2::CpuVendor;
using nyav2::KernelChoice;
using nyav2::KernelRequest;
using nyav2::KernelTable;
using nyav2::KernelTuning;
using nyav2::PlaneView;
using nyav2::Residual;
using nyav2::Sample;

constexpr int size = 16;
constexpr BitDepth depth = BitDepth::Ten;

std::vector<Sample> random_block(std::mt19937& rng) {
    std::uniform_int_distribution<int> value(0, nyav2::max_sample(depth));
    std::vector<Sample> block(static_cast<size_t>(size) * size);
    std::ranges::generate(block, [&] {
        return static_cast<Sample>(value(rng));
    });
    return block;
}

void every_entry_is_set(KernelTable const& table) {
    CHECK(table.sad != nullptr);
    CHECK(table.sse != nullptr);
    CHECK(table.variance != nullptr);
    CHECK(table.hadamard_8x8 != nullptr);
    CHECK(table.satd != nullptr);
    CHECK(table.hadamard_satd != nullptr);
    CHECK(table.min_dc_v_h_satd != nullptr);
    CHECK(table.compute_residual != nullptr);
    CHECK(table.compute_residual_sse != nullptr);
    CHECK(table.residual_abs_sum != nullptr);
    for (nyav2::IntraPredictFn const predictor : table.predict_intra) {
        CHECK(predictor != nullptr);
    }
    CHECK(table.predict_directional_z1_idif != nullptr);
    CHECK(table.predict_directional_z2_idif != nullptr);
    CHECK(table.predict_directional_z3_idif != nullptr);
    CHECK(table.blend_ibp_z1 != nullptr);
    CHECK(table.blend_ibp_z3 != nullptr);
    CHECK(table.filter_intra_edge != nullptr);
    CHECK(table.subsample_luma != nullptr);
    CHECK(table.subtract_luma_average != nullptr);
    CHECK(table.predict_cfl != nullptr);
    CHECK(table.sample_sums != nullptr);
    CHECK(table.cdef_find_dir != nullptr);
    CHECK(table.cdef_filter_block != nullptr);
    CHECK(table.cdef_pair_totals != nullptr);
    CHECK(table.deblock_edge != nullptr);
    CHECK(table.ccso_filter_block != nullptr);
    CHECK(table.gdf_set_lap_and_cls_unit != nullptr);
    CHECK(table.gdf_inference_unit != nullptr);
    CHECK(table.gdf_compensation_unit != nullptr);
    CHECK(table.convolve_nonsep != nullptr);
    CHECK(table.convolve_nonsep_dual != nullptr);
    CHECK(table.pc_wiener_classify != nullptr);
    CHECK(table.pc_wiener_filter != nullptr);
    CHECK(table.filter_add != nullptr);
    CHECK(table.filter_finish != nullptr);
    CHECK(table.forward_transform_2d != nullptr);
    CHECK(table.inverse_transform_2d_add != nullptr);
    CHECK(table.convolve_horizontal != nullptr);
    CHECK(table.convolve_vertical != nullptr);
    CHECK(table.convolve_vertical_distortion != nullptr);
    CHECK(table.convolve_vertical_compound != nullptr);
    CHECK(table.compound_average != nullptr);
    CHECK(table.blend_compound != nullptr);
    CHECK(table.blend_inter_intra != nullptr);
    CHECK(table.warp_affine != nullptr);
    CHECK(table.warp_extended != nullptr);
    CHECK(table.opfl_difference != nullptr);
    CHECK(table.opfl_gradients != nullptr);
    CHECK(table.refinemv_sad != nullptr);
    CHECK(table.apply_bawp != nullptr);
    CHECK(table.nn_dot != nullptr);
    CHECK(table.nn_conv_row != nullptr);
    CHECK(table.nn_dot_f32 != nullptr);
    CHECK(table.downsample_2x2 != nullptr);
    CHECK(table.sad_grid != nullptr);
    CHECK(table.sad_row_16 != nullptr);
    CHECK(table.cell_bounds != nullptr);
    CHECK(table.sad_grid_row != nullptr);
    CHECK(table.dequantize_block != nullptr);
    CHECK(table.scale_coefficients != nullptr);
}

// The inter kernels through the table against the scalar ones, on a 16x16 block.
void inter_matches_scalar(KernelTable const& table, std::mt19937& rng) {
    constexpr int taps = nyav2::subpel_taps;
    constexpr int source_side = size + taps - 1;
    constexpr auto count = static_cast<size_t>(size) * size;
    constexpr auto count_offset = static_cast<ptrdiff_t>(count);
    std::uniform_int_distribution<int> value(0, nyav2::max_sample(depth));
    std::uniform_int_distribution<int> phase(0, nyav2::subpel_phases - 1);
    std::vector<Sample> source(static_cast<size_t>(source_side) * source_side);
    std::ranges::generate(source, [&] {
        return static_cast<Sample>(value(rng));
    });
    ConstPlaneView const src(source.data(), source_side, source_side, source_side);
    auto const kernel = [&] {
        return nyav2::subpel_kernel(nyav2::InterpFilter::EightTapSharp, size, phase(rng));
    };
    auto const block = [](auto& v) {
        using T = std::remove_reference_t<decltype(v[0])>;
        return nyav2::BasicPlaneView<T>(v.data(), size, size, size);
    };
    auto const cblock = [](auto const& v) {
        using T = std::remove_reference_t<decltype(v[0])>;
        return nyav2::BasicPlaneView<T>(v.data(), size, size, size);
    };

    // Sub-pixel filters.
    nyav2::SubpelKernel const kx = kernel();
    nyav2::SubpelKernel const ky = kernel();
    constexpr auto im_count = static_cast<size_t>(size) * source_side;
    std::vector<nyav2::InterIntermediate> im(im_count);
    std::vector<nyav2::InterIntermediate> im_scalar(im_count);
    nyav2::InterIntermediateView const im_view(im.data(), size, size, source_side);
    table.convolve_horizontal(src, kx, im_view, depth);
    nyav2::convolve_horizontal(
        src,
        kx,
        nyav2::InterIntermediateView(im_scalar.data(), size, size, source_side),
        depth
    );
    CHECK(im == im_scalar);
    std::vector<Sample> single(count);
    std::vector<Sample> single_scalar(count);
    table.convolve_vertical(im_view, ky, block(single), depth);
    nyav2::convolve_vertical(im_view, ky, block(single_scalar), depth);
    CHECK(single == single_scalar);
    std::vector<nyav2::InterPred> pred0(count);
    std::vector<nyav2::InterPred> pred0_scalar(count);
    table.convolve_vertical_compound(im_view, ky, block(pred0), depth);
    nyav2::convolve_vertical_compound(im_view, ky, block(pred0_scalar), depth);
    CHECK(pred0 == pred0_scalar);

    // A second prediction, warped, so both kinds of writer feed the combinations.
    nyav2::WarpModel model;
    model.params = {32768, -16384, 66000, 300, -500, 65000};
    std::vector<nyav2::InterPred> pred1(count);
    std::vector<nyav2::InterPred> pred1_scalar(count);
    nyav2::InterRounding const rounding = nyav2::inter_rounding(depth, true);
    ConstPlaneView const ref(source.data(), source_side, source_side, source_side);
    auto const target = [&](std::vector<nyav2::InterPred>& out) {
        return nyav2::WarpTarget{.pred = block(out), .x = 3, .y = 2, .sub = {}};
    };
    table.warp_affine(ref, model, target(pred1), rounding);
    nyav2::warp_affine(ref, model, target(pred1_scalar), rounding);
    CHECK(pred1 == pred1_scalar);
    std::vector<nyav2::WarpBox> const boxes(
        nyav2::warp_box_count(size, size),
        nyav2::WarpBox{.first_x = 1, .first_y = 2, .last_x = 17, .last_y = 20}
    );
    std::vector<nyav2::InterPred> extended(count);
    std::vector<nyav2::InterPred> extended_scalar(count);
    table.warp_extended(ref, model, target(extended), {}, boxes, rounding);
    nyav2::warp_extended(ref, model, target(extended_scalar), {}, boxes, rounding);
    CHECK(extended == extended_scalar);

    // Combinations.
    std::vector<Sample> average(count);
    std::vector<Sample> average_scalar(count);
    table.compound_average(cblock(pred0), cblock(pred1), 12, block(average), depth);
    nyav2::compound_average(cblock(pred0), cblock(pred1), 12, block(average_scalar), depth);
    CHECK(average == average_scalar);

    std::vector<nyav2::MaskWeight> mask(count);
    nyav2::wedge_mask(nyav2::BlockSize::Block16x16, 5, 1, block(mask));
    std::vector<Sample> blended(count);
    std::vector<Sample> blended_scalar(count);
    table.blend_compound(block(blended), cblock(pred0), cblock(pred1), cblock(mask), {}, depth);
    nyav2::blend_compound(
        block(blended_scalar),
        cblock(pred0),
        cblock(pred1),
        cblock(mask),
        {},
        depth
    );
    CHECK(blended == blended_scalar);

    nyav2::smooth_inter_intra_mask(nyav2::InterIntraMode::Smooth, block(mask));
    std::vector<Sample> const intra(source.begin(), source.begin() + count_offset);
    table.blend_inter_intra(block(blended), cblock(intra), cblock(mask), {});
    nyav2::blend_inter_intra(block(blended_scalar), cblock(intra), cblock(mask), {});
    CHECK(blended == blended_scalar);
}

// A call through the table gives what the scalar kernel gives. Until a level has variants of
// its own this holds trivially; it is the test a SIMD variant has to pass.
void matches_scalar(KernelTable const& table, std::mt19937& rng) {
    std::vector<Sample> const a = random_block(rng);
    std::vector<Sample> const b = random_block(rng);
    ConstPlaneView const view_a(a.data(), size, size, size);
    ConstPlaneView const view_b(b.data(), size, size, size);

    // Dsp
    CHECK(table.sad(view_a, view_b) == nyav2::sad(view_a, view_b));
    CHECK(table.sse(view_a, view_b) == nyav2::sse(view_a, view_b));
    CHECK(table.variance(view_a, view_b, depth).sse == nyav2::variance(view_a, view_b, depth).sse);

    std::array<Residual, 64> diff{};
    for (size_t i = 0; i < diff.size(); ++i) {
        diff[i] = static_cast<Residual>(a[i] - b[i]);
    }
    ConstResidualView const diff_view(diff.data(), 8, 8, 8);
    std::array<nyav2::Coeff, 64> ours{};
    std::array<nyav2::Coeff, 64> scalar{};
    table.hadamard_8x8(diff_view, ours);
    nyav2::hadamard_8x8(diff_view, scalar);
    CHECK(ours == scalar);
    CHECK(table.satd(ours) == nyav2::satd(scalar));

    // Intra: every predictor, with the above-left sample, the above-right sample and the
    // below-left sample all present.
    std::vector<Sample> predicted(a.size());
    std::vector<Sample> expected(a.size());
    nyav2::ConstIntraEdge const above(std::span<Sample const>(a.data(), size + 2), 1);
    nyav2::ConstIntraEdge const left(std::span<Sample const>(b.data(), size + 1), 0);
    for (size_t i = 0; i < nyav2::intra_predictor_count; ++i) {
        auto const kind = static_cast<nyav2::IntraPredictor>(i);
        table.intra_predictor(kind)(
            PlaneView(predicted.data(), size, size, size),
            above,
            left,
            depth
        );
        nyav2::scalar_intra_predictors[i](
            PlaneView(expected.data(), size, size, size),
            above,
            left,
            depth
        );
        CHECK(predicted == expected);
    }

    // Transform
    std::array<Residual, 256> residual{};
    for (size_t i = 0; i < residual.size(); ++i) {
        residual[i] = static_cast<Residual>(a[i] - b[i]);
    }
    nyav2::ForwardTransformParams const forward_params{
        .tx_size = nyav2::TxSize::Tx16x16,
        .tx_type = nyav2::TxType::DctDct,
        .bit_depth = depth,
        .lossless = false,
        .use_ddt = false,
    };
    std::array<nyav2::Coeff, 256> coeffs{};
    std::array<nyav2::Coeff, 256> scalar_coeffs{};
    ConstResidualView const residual_view(residual.data(), size, size, size);
    table.forward_transform_2d(residual_view, coeffs, forward_params);
    nyav2::forward_transform_2d(residual_view, scalar_coeffs, forward_params);
    CHECK(coeffs == scalar_coeffs);
    nyav2::Inverse2dParams const inverse_params{
        .tx_size = nyav2::TxSize::Tx16x16,
        .tx_type = nyav2::TxType::DctDct,
        .bit_depth = depth,
        .eob = 256,
        .lossless = false,
        .use_ddt = false,
    };
    std::ranges::copy(a, predicted.begin());
    std::ranges::copy(a, expected.begin());
    table.inverse_transform_2d_add(
        coeffs,
        PlaneView(predicted.data(), size, size, size),
        inverse_params
    );
    nyav2::inverse_transform_2d_add(
        scalar_coeffs,
        PlaneView(expected.data(), size, size, size),
        inverse_params
    );
    CHECK(predicted == expected);

    // Filter
    ConstPlaneView const block(a.data(), size, 8, 8);
    CHECK(table.cdef_find_dir(block, depth) == nyav2::cdef_find_dir(block, depth));
}

// The variant test of one table entry: it runs the entry of `table` against the scalar kernel
// on every input class the kernel accepts (variant_check.hpp).
using VariantCheck = void (*)(KernelTable const& table, std::mt19937& rng);

// One entry of `KernelTable`, its size (to prove the list complete) and its variant test. An
// entry without a test (`check` null) must hold the scalar kernel at every level.
struct Entry {
    std::string_view name;
    size_t bytes = 0;
    bool (*same)(KernelTable const& a, KernelTable const& b) = nullptr;
    VariantCheck check = nullptr;

    [[nodiscard]] bool is_scalar(KernelTable const& table) const {
        return same(table, nyav2::kernel_table(CpuLevel::Scalar));
    }
};

template<auto Member>
constexpr Entry entry(std::string_view name, VariantCheck check = nullptr) {
    return {
        .name = name,
        .bytes = sizeof(std::declval<KernelTable&>().*Member),
        .same =
            [](KernelTable const& a, KernelTable const& b) {
                return a.*Member == b.*Member;
            },
        .check = check,
    };
}

// Every entry of the table. A new entry must be added here (the size check below fails
// otherwise), and a level may replace an entry only when the entry names its variant test.
constexpr std::array entries{
    entry<&KernelTable::sad>("sad", nyav2::test::check_sad),
    entry<&KernelTable::sse>("sse", nyav2::test::check_sse),
    entry<&KernelTable::variance>("variance", nyav2::test::check_variance),
    entry<&KernelTable::hadamard_8x8>("hadamard_8x8", nyav2::test::check_hadamard_8x8),
    entry<&KernelTable::satd>("satd", nyav2::test::check_satd),
    entry<&KernelTable::hadamard_satd>("hadamard_satd", nyav2::test::check_hadamard_satd),
    entry<&KernelTable::min_dc_v_h_satd>("min_dc_v_h_satd", nyav2::test::check_min_dc_v_h_satd),
    entry<&KernelTable::compute_residual>("compute_residual", nyav2::test::check_compute_residual),
    entry<&KernelTable::compute_residual_sse>(
        "compute_residual_sse",
        nyav2::test::check_compute_residual_sse
    ),
    entry<&KernelTable::residual_abs_sum>("residual_abs_sum", nyav2::test::check_residual_abs_sum),
    entry<&KernelTable::downsample_2x2>("downsample_2x2", nyav2::test::check_downsample_2x2),
    entry<&KernelTable::sad_grid>("sad_grid", nyav2::test::check_sad_grid),
    entry<&KernelTable::sad_row_16>("sad_row_16", nyav2::test::check_sad_row_16),
    entry<&KernelTable::cell_bounds>("cell_bounds", nyav2::test::check_cell_bounds),
    entry<&KernelTable::sad_grid_row>("sad_grid_row", nyav2::test::check_sad_grid_row),
    entry<&KernelTable::dequantize_block>("dequantize_block", nyav2::test::check_dequantize_block),
    entry<&KernelTable::scale_coefficients>(
        "scale_coefficients",
        nyav2::test::check_scale_coefficients
    ),
    entry<&KernelTable::tcq_search>("tcq_search", nyav2::test::check_tcq_search),
    entry<&KernelTable::tcq_block_candidates>(
        "tcq_block_candidates",
        nyav2::test::check_tcq_block_candidates
    ),
    entry<&KernelTable::tcq_block_walk>("tcq_block_walk", nyav2::test::check_tcq_block_walk),
    entry<&KernelTable::coeff_error>("coeff_error", nyav2::test::check_coeff_error),
    entry<&KernelTable::scan_end_scaled>("scan_end_scaled", nyav2::test::check_scan_end_scaled),
    entry<&KernelTable::round_plain_levels>(
        "round_plain_levels",
        nyav2::test::check_round_plain_levels
    ),
    entry<&KernelTable::round_tcq_levels>("round_tcq_levels", nyav2::test::check_round_tcq_levels),
    entry<&KernelTable::tcq_indices>("tcq_indices", nyav2::test::check_tcq_indices),
    entry<&KernelTable::level_map_rate>("level_map_rate", nyav2::test::check_level_map_rate),
    entry<&KernelTable::predict_intra>("predict_intra", nyav2::test::check_predict_intra),
    entry<&KernelTable::predict_directional_z1_idif>(
        "predict_directional_z1_idif",
        nyav2::test::check_predict_directional_z1_idif
    ),
    entry<&KernelTable::predict_directional_z2_idif>(
        "predict_directional_z2_idif",
        nyav2::test::check_predict_directional_z2_idif
    ),
    entry<&KernelTable::predict_directional_z3_idif>(
        "predict_directional_z3_idif",
        nyav2::test::check_predict_directional_z3_idif
    ),
    entry<&KernelTable::blend_ibp_z1>("blend_ibp_z1", nyav2::test::check_blend_ibp_z1),
    entry<&KernelTable::blend_ibp_z3>("blend_ibp_z3", nyav2::test::check_blend_ibp_z3),
    entry<&KernelTable::filter_intra_edge>(
        "filter_intra_edge",
        nyav2::test::check_filter_intra_edge
    ),
    entry<&KernelTable::dip_matrix>("dip_matrix", nyav2::test::check_dip_matrix),
    entry<&KernelTable::subsample_luma>("subsample_luma", nyav2::test::check_subsample_luma),
    entry<&KernelTable::subtract_luma_average>(
        "subtract_luma_average",
        nyav2::test::check_subtract_luma_average
    ),
    entry<&KernelTable::predict_cfl>("predict_cfl", nyav2::test::check_predict_cfl),
    entry<&KernelTable::predict_mhccp>("predict_mhccp", nyav2::test::check_predict_mhccp),
    entry<&KernelTable::sample_sums>("sample_sums", nyav2::test::check_sample_sums),
    entry<&KernelTable::forward_transform_2d>(
        "forward_transform_2d",
        nyav2::test::check_forward_transform_2d
    ),
    entry<&KernelTable::inverse_transform_2d_add>(
        "inverse_transform_2d_add",
        nyav2::test::check_inverse_transform_2d_add
    ),
    entry<&KernelTable::forward_secondary_transform>(
        "forward_secondary_transform",
        nyav2::test::check_forward_secondary_transform
    ),
    entry<&KernelTable::inverse_secondary_transform>(
        "inverse_secondary_transform",
        nyav2::test::check_inverse_secondary_transform
    ),
    entry<&KernelTable::cdef_find_dir>("cdef_find_dir", nyav2::test::check_cdef_find_dir),
    entry<&KernelTable::cdef_filter_block>(
        "cdef_filter_block",
        nyav2::test::check_cdef_filter_block
    ),
    entry<&KernelTable::cdef_pair_totals>("cdef_pair_totals", nyav2::test::check_cdef_pair_totals),
    entry<&KernelTable::deblock_edge>("deblock_edge", nyav2::test::check_deblock_edge),
    entry<&KernelTable::ccso_filter_block>(
        "ccso_filter_block",
        nyav2::test::check_ccso_filter_block
    ),
    entry<&KernelTable::gdf_set_lap_and_cls_unit>(
        "gdf_set_lap_and_cls_unit",
        nyav2::test::check_gdf_lap_and_cls
    ),
    entry<&KernelTable::gdf_inference_unit>("gdf_inference_unit", nyav2::test::check_gdf_inference),
    entry<&KernelTable::gdf_compensation_unit>(
        "gdf_compensation_unit",
        nyav2::test::check_gdf_compensation
    ),
    entry<&KernelTable::convolve_nonsep>("convolve_nonsep", nyav2::test::check_convolve_nonsep),
    entry<&KernelTable::convolve_nonsep_dual>(
        "convolve_nonsep_dual",
        nyav2::test::check_convolve_nonsep_dual
    ),
    entry<&KernelTable::pc_wiener_classify>(
        "pc_wiener_classify",
        nyav2::test::check_pc_wiener_classify
    ),
    entry<&KernelTable::pc_wiener_filter>("pc_wiener_filter", nyav2::test::check_pc_wiener_filter),
    entry<&KernelTable::filter_add>("filter_add", nyav2::test::check_filter_add),
    entry<&KernelTable::filter_finish>("filter_finish", nyav2::test::check_filter_finish),
    entry<&KernelTable::convolve_horizontal>(
        "convolve_horizontal",
        nyav2::test::check_convolve_horizontal
    ),
    entry<&KernelTable::convolve_vertical>(
        "convolve_vertical",
        nyav2::test::check_convolve_vertical
    ),
    entry<&KernelTable::convolve_vertical_distortion>(
        "convolve_vertical_distortion",
        nyav2::test::check_convolve_vertical_distortion
    ),
    entry<&KernelTable::convolve_vertical_compound>(
        "convolve_vertical_compound",
        nyav2::test::check_convolve_vertical_compound
    ),
    entry<&KernelTable::compound_average>("compound_average", nyav2::test::check_compound_average),
    entry<&KernelTable::blend_compound>("blend_compound", nyav2::test::check_blend_compound),
    entry<&KernelTable::blend_inter_intra>(
        "blend_inter_intra",
        nyav2::test::check_blend_inter_intra
    ),
    entry<&KernelTable::warp_affine>("warp_affine", nyav2::test::check_warp_affine),
    entry<&KernelTable::warp_extended>("warp_extended", nyav2::test::check_warp_extended),
    entry<&KernelTable::opfl_difference>("opfl_difference", nyav2::test::check_opfl_difference),
    entry<&KernelTable::opfl_gradients>("opfl_gradients", nyav2::test::check_opfl_gradients),
    entry<&KernelTable::refinemv_sad>("refinemv_sad", nyav2::test::check_refinemv_sad),
    entry<&KernelTable::apply_bawp>("apply_bawp", nyav2::test::check_apply_bawp),
    entry<&KernelTable::nn_dot>("nn_dot", nyav2::test::check_nn_dot),
    entry<&KernelTable::nn_conv_row>("nn_conv_row", nyav2::test::check_nn_conv_row),
    entry<&KernelTable::nn_dot_f32>("nn_dot_f32", nyav2::test::check_nn_dot_f32),
};

static_assert(
    std::accumulate(
        entries.begin(),
        entries.end(),
        size_t{0},
        [](size_t sum, Entry const& e) {
            return sum + e.bytes;
        }
    ) == sizeof(KernelTable),
    "every KernelTable entry must be listed in `entries`, with its variant test"
);

// Runs the variant test of every entry `table` (a level's or a tuning's, named `label`)
// replaces, and fails on a replaced entry that has none. A table this machine cannot run is only
// checked for missing tests.
void variants_are_tested(
    KernelTable const& table,
    std::string_view label,
    bool runs,
    std::mt19937& rng
) {
    for (Entry const& e : entries) {
        if (e.is_scalar(table)) {
            continue;
        }
        if (e.check == nullptr) {
            std::println(
                stderr,
                "{}: entry {} is not the scalar kernel and has no variant test",
                label,
                e.name
            );
            CHECK(e.check != nullptr);
            continue;
        }
        if (!runs) {
            std::println(stderr, "{}: {} not run, this machine lacks the level", label, e.name);
            continue;
        }
        e.check(table, rng);
    }
}

// The levels meson builds libraries for (`simd_levels` in Source/Lib/meson.build) are the levels
// of `cpu_levels`, of the same architectures; and the architecture meson compiled the detection
// of is the one `detect_cpu` reports.
void meson_agrees() {
    std::vector<std::string> listed;
    std::string_view rest = NYAV2_MESON_LEVELS;
    while (!rest.empty()) {
        size_t const end = std::min(rest.find(' '), rest.size());
        listed.emplace_back(rest.substr(0, end));
        rest.remove_prefix(std::min(end + 1, rest.size()));
    }
    std::vector<std::string> described;
    for (CpuLevelInfo const& info : nyav2::cpu_levels) {
        if (info.level != CpuLevel::Scalar) {
            described.push_back(
                std::string(nyav2::cpu_arch_name(info.arch)) + ":" + std::string(info.name)
            );
        }
    }
    std::ranges::sort(listed);
    std::ranges::sort(described);
    if (listed != described) {
        std::println(
            stderr,
            "meson's levels \"{}\" are not cpu_levels' (Kernel/cpu_features.hpp)",
            NYAV2_MESON_LEVELS
        );
    }
    CHECK(listed == described);
    CHECK(nyav2::cpu_arch_name(nyav2::detect_cpu().arch) == NYAV2_MESON_SIMD_ARCH);
}

// A level of an architecture the build has no levels for has the scalar table, and so does
// every level of a build without SIMD: nothing of another ISA is linked in.
void other_architectures_are_scalar() {
    CpuArch const built = nyav2::detect_cpu().arch;
    for (CpuLevelInfo const& info : nyav2::cpu_levels) {
        if (info.arch != built) {
            CHECK(&nyav2::kernel_table(info.level) == &nyav2::kernel_table(CpuLevel::Scalar));
        }
    }
}

// The level choice on made-up CPUs: the deepest level the CPU runs, under the cap.
void the_level_follows_the_cpu() {
    CpuDescription const v3{.arch = CpuArch::X86, .features = {CpuFeature::X86V3}};
    CpuDescription const v4{
        .arch = CpuArch::X86,
        .features = {CpuFeature::X86V3, CpuFeature::X86V4},
    };
    CpuDescription const sve2{
        .arch = CpuArch::Aarch64,
        .features = {CpuFeature::Neon, CpuFeature::Sve2},
    };
    auto const level = [](CpuDescription const& cpu, std::optional<CpuLevel> cap) {
        return nyav2::choose_kernels(cpu, {.cap = cap, .tuning = "none"}).level;
    };
    CHECK(level({}, std::nullopt) == CpuLevel::Scalar);
    CHECK(level(v3, std::nullopt) == CpuLevel::Avx2);
    CHECK(level(v4, std::nullopt) == CpuLevel::Avx512);
    CHECK(level(v4, CpuLevel::Avx2) == CpuLevel::Avx2);
    CHECK(level(v4, CpuLevel::Scalar) == CpuLevel::Scalar);
    CHECK(level(v4, CpuLevel::Neon) == CpuLevel::Scalar);
    CHECK(level(sve2, std::nullopt) == CpuLevel::Sve2);
    CHECK(level(sve2, CpuLevel::Neon) == CpuLevel::Neon);
    CHECK(level(sve2, CpuLevel::Avx512) == CpuLevel::Scalar);
    // A level needs its base: SVE2 without Advanced SIMD runs neither.
    CHECK(
        level({.arch = CpuArch::Aarch64, .features = {CpuFeature::Sve2}}, std::nullopt)
        == CpuLevel::Scalar
    );
    // Features of another architecture count for nothing.
    CHECK(
        level({.arch = CpuArch::Riscv64, .features = v4.features}, std::nullopt) == CpuLevel::Scalar
    );
    for (CpuLevelInfo const& info : nyav2::cpu_levels) {
        KernelChoice const choice =
            nyav2::choose_kernels(v4, {.cap = info.level, .tuning = "none"});
        CHECK(choice.table == &nyav2::kernel_table(choice.level));
        CHECK(choice.tuning == nullptr);
    }
}

// The caps the environment and the encoder set, and that a misspelt level turns every variant
// off.
void the_caps_combine() {
    CHECK(!nyav2::cpu_level_cap(nullptr).has_value());
    CHECK(!nyav2::cpu_level_cap("").has_value());
    CHECK(nyav2::cpu_level_cap("scalar") == CpuLevel::Scalar);
    CHECK(nyav2::cpu_level_cap("avx2") == CpuLevel::Avx2);
    CHECK(nyav2::cpu_level_cap("avx512") == CpuLevel::Avx512);
    CHECK(nyav2::cpu_level_cap("sve2") == CpuLevel::Sve2);
    CHECK(nyav2::cpu_level_cap("avx") == CpuLevel::Scalar);
    for (CpuLevelInfo const& info : nyav2::cpu_levels) {
        CHECK(nyav2::cpu_level_from_name(info.name) == info.level);
        CHECK(nyav2::cpu_level_includes(info.level, CpuLevel::Scalar));
        CHECK(nyav2::cpu_level_meet(info.level, info.level) == info.level);
    }

    KernelRequest const none = nyav2::kernel_request(std::nullopt, nullptr, nullptr);
    CHECK(!none.cap.has_value());
    CHECK(!none.tuning.has_value());
    CHECK(!nyav2::kernel_request(std::nullopt, "", "").tuning.has_value());
    CHECK(nyav2::kernel_request(CpuLevel::Avx512, "avx2", nullptr).cap == CpuLevel::Avx2);
    CHECK(nyav2::kernel_request(CpuLevel::Avx2, "avx512", nullptr).cap == CpuLevel::Avx2);
    CHECK(nyav2::kernel_request(CpuLevel::Avx2, nullptr, nullptr).cap == CpuLevel::Avx2);
    CHECK(nyav2::kernel_request(CpuLevel::Sve2, "avx512", nullptr).cap == CpuLevel::Scalar);
    CHECK(nyav2::kernel_request(std::nullopt, "sve2", "zen5").tuning == "zen5");

    // What the process selects is the choice for this machine and its environment.
    char const* const level =
        std::getenv(nyav2::cpu_level_variable); // NOLINT(concurrency-mt-unsafe)
    char const* const tuning =
        std::getenv(nyav2::cpu_tuning_variable); // NOLINT(concurrency-mt-unsafe)
    KernelChoice const expected = nyav2::choose_kernels(
        nyav2::detect_cpu(),
        nyav2::kernel_request(std::nullopt, level, tuning)
    );
    KernelChoice const selected = nyav2::select_kernels();
    CHECK(selected.level == expected.level);
    CHECK(selected.table == expected.table);
    CHECK(&nyav2::select_kernel_table() == expected.table);
    CHECK(&nyav2::select_kernel_table(CpuLevel::Scalar) == &nyav2::kernel_table(CpuLevel::Scalar));
}

// A tuning replaces its level's table on the CPUs it matches, or when the request names it, and
// nowhere else. The tuning here is the test's own; the build's tunings are checked in `main`.
void tunings_apply_to_their_level() {
    KernelTable const& scalar = nyav2::kernel_table(CpuLevel::Scalar);
    std::array const tunings{
        KernelTuning{
            .name = "test-zen5",
            .level = CpuLevel::Avx512,
            .vendor = CpuVendor::Amd,
            .family = 0x1a,
            .first_model = 0x00,
            .last_model = 0x4f,
            .table = &scalar,
        },
    };
    CpuDescription zen5{
        .arch = CpuArch::X86,
        .features = {CpuFeature::X86V3, CpuFeature::X86V4},
        .vendor = CpuVendor::Amd,
        .family = 0x1a,
        .model = 0x44,
    };
    auto const choose = [&](CpuDescription const& cpu, KernelRequest const& request) {
        return nyav2::choose_kernels(cpu, request, tunings);
    };
    KernelChoice const matched = choose(zen5, {});
    CHECK(matched.level == CpuLevel::Avx512);
    CHECK(matched.tuning == tunings.data());
    CHECK(matched.table == &scalar);
    // Off by name, by an unknown name, and when the cap leaves another level.
    CHECK(choose(zen5, {.tuning = "none"}).tuning == nullptr);
    CHECK(choose(zen5, {.tuning = "zen6"}).tuning == nullptr);
    CHECK(choose(zen5, {.cap = CpuLevel::Avx2}).tuning == nullptr);
    CHECK(choose(zen5, {.cap = CpuLevel::Avx2}).table == &nyav2::kernel_table(CpuLevel::Avx2));
    // Another model, family or vendor does not match; naming the tuning forces it.
    CpuDescription other = zen5;
    other.model = 0x50;
    CHECK(choose(other, {}).tuning == nullptr);
    other = zen5;
    other.family = 0x19;
    CHECK(choose(other, {}).tuning == nullptr);
    other.vendor = CpuVendor::Intel;
    CHECK(choose(other, {}).tuning == nullptr);
    CHECK(choose(other, {.tuning = "test-zen5"}).tuning == tunings.data());
    // Forcing never raises the level: a CPU without AVX-512 keeps its AVX2 table.
    other.features = {CpuFeature::X86V3};
    CHECK(choose(other, {.tuning = "test-zen5"}).tuning == nullptr);
    CHECK(choose(other, {.tuning = "test-zen5"}).level == CpuLevel::Avx2);
}

// Each tuning of the build is of a level of its architecture, has a unique name that is not a
// way to turn tuning off, changes at least one entry of its level's table, and every entry it
// changes has a variant test, which runs here when this machine runs the level.
void build_tunings_are_tested(std::mt19937& rng) {
    CpuDescription const cpu = nyav2::detect_cpu();
    std::vector<std::string_view> names;
    for (KernelTuning const& tuning : nyav2::kernel_tunings()) {
        CHECK(nyav2::cpu_level_info(tuning.level).arch == cpu.arch);
        CHECK(tuning.table != nullptr);
        CHECK(!tuning.name.empty());
        CHECK(tuning.name != "none");
        CHECK(std::ranges::find(names, tuning.name) == names.end());
        names.push_back(tuning.name);
        KernelTable const& level = nyav2::kernel_table(tuning.level);
        CHECK(std::ranges::any_of(entries, [&](Entry const& e) {
            return !e.same(*tuning.table, level);
        }));
        variants_are_tested(*tuning.table, tuning.name, nyav2::cpu_runs(cpu, tuning.level), rng);
    }
}

} // namespace

int main() {
    // A fixed seed keeps a failure reproducible.
    std::mt19937 rng(2026); // NOLINT(bugprone-random-generator-seed,cert-msc32-c,cert-msc51-cpp)
    CpuDescription const cpu = nyav2::detect_cpu();
    for (CpuLevelInfo const& info : nyav2::cpu_levels) {
        KernelTable const& table = nyav2::kernel_table(info.level);
        every_entry_is_set(table);
        CHECK(!info.name.empty());
        bool const runs = nyav2::cpu_runs(cpu, info.level);
        if (runs) {
            for (int i = 0; i < 20; ++i) {
                matches_scalar(table, rng);
                inter_matches_scalar(table, rng);
            }
        }
        if (info.level != CpuLevel::Scalar) {
            variants_are_tested(table, info.name, runs, rng);
        }
    }
    build_tunings_are_tested(rng);
    meson_agrees();
    other_architectures_are_scalar();
    the_level_follows_the_cpu();
    the_caps_combine();
    tunings_apply_to_their_level();
    return check_result();
}
