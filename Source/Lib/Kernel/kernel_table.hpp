#pragma once

#include "Common/sample.hpp"
#include "Dsp/block_match.hpp"
#include "Dsp/distortion.hpp"
#include "Dsp/residual.hpp"
#include "Filter/ccso_block.hpp"
#include "Filter/cdef_block.hpp"
#include "Filter/deblock_kernels.hpp"
#include "Filter/gdf_block.hpp"
#include "Filter/restoration_kernels.hpp"
#include "Filter/temporal_kernels.hpp"
#include "Inter/blend.hpp"
#include "Inter/convolve.hpp"
#include "Inter/inter_types.hpp"
#include "Inter/interp_filters.hpp"
#include "Inter/masks.hpp"
#include "Inter/refinement.hpp"
#include "Inter/warp.hpp"
#include "Intra/cfl.hpp"
#include "Intra/intra_block.hpp"
#include "Intra/intra_directional.hpp"
#include "Intra/intra_edge.hpp"
#include "Intra/intra_predictors.hpp"
#include "Intra/sample_sums.hpp"
#include "Kernel/cpu_features.hpp"
#include "Quant/qmatrix.hpp"
#include "Quant/quantize.hpp"
#include "Quant/tcq_search.hpp"
#include "Transform/forward_2d.hpp"
#include "Transform/inverse_2d.hpp"
#include "Transform/secondary.hpp"

#include <array>
#include <cstddef>
#include <cstdint>
#include <span>

namespace nyav2 {

// One function pointer per dispatched kernel. There is one immutable table per `CpuLevel`.
// The encoder picks a table once, at start, and passes it down by reference; nothing mutable
// is global, so a test can run two levels side by side and compare them.
//
// Every variant of a kernel has the signature of its entry here and the same contract as the
// scalar version. A level that has no variant of its own inherits the entry of the level below.
struct KernelTable {
    // Dsp
    uint32_t (*sad)(ConstPlaneView a, ConstPlaneView b);
    int64_t (*sse)(ConstPlaneView a, ConstPlaneView b);
    VarianceResult (*variance)(ConstPlaneView a, ConstPlaneView b, BitDepth depth);
    void (*hadamard_8x8)(ConstResidualView diff, std::span<Coeff> coeff);
    int (*satd)(std::span<Coeff const> coeff);
    // The SATD of a block of 8x8 tiles: `hadamard_8x8` and `satd` of each, summed.
    int64_t (*hadamard_satd)(ConstResidualView diff);
    // The residual of a block, with its SSE where the search wants it, and the sum of its
    // absolute values.
    void (*compute_residual)(
        ConstPlaneView source,
        ConstPlaneView prediction,
        ResidualView residual
    );
    int64_t (*compute_residual_sse)(
        ConstPlaneView source,
        ConstPlaneView prediction,
        ResidualView residual
    );
    uint32_t (*residual_abs_sum)(ConstResidualView residual);
    void (*downsample_2x2)(ConstPlaneView src, PlaneView dst);
    void (*sad_grid)(
        ConstPlaneView src,
        ConstPlaneView ref,
        int cell_rows,
        std::span<uint32_t> sads
    );

    // Quant: the decoder's dequantizer, and the coefficients in fractions of their steps that
    // the trellis quantizers start from.
    void (*dequantize_block)(
        std::span<Coeff const> levels,
        std::array<int32_t, 2> const& dequant,
        std::span<QmVal const> inverse_matrix,
        int shift,
        BitDepth depth,
        std::span<Coeff> out
    );
    void (*scale_coefficients)(
        std::span<Coeff const> coeff,
        std::span<int32_t const> step,
        int bits,
        std::span<int64_t> out
    );
    TcqSearchResult (*tcq_search)(
        TcqSearchArgs const& args,
        TcqTrellis& trellis,
        TcqScratch& scratch
    );
    CoeffError (*coeff_error)(std::span<Coeff const> coeff, std::span<Coeff const> dqcoeff);

    // Intra: indexed by `IntraPredictor`.
    std::array<IntraPredictFn, intra_predictor_count> predict_intra;
    // The IDIF directional zones and what `predict_intra_block` runs around them: the IBP
    // blends and the smoothing of the reference edges.
    DirectionalZ1IdifFn predict_directional_z1_idif;
    DirectionalZ2IdifFn predict_directional_z2_idif;
    DirectionalZ3IdifFn predict_directional_z3_idif;
    IbpBlendFn blend_ibp_z1;
    IbpBlendFn blend_ibp_z3;
    FilterIntraEdgeFn filter_intra_edge;
    // Chroma from luma: the luma downsampling, its average removal and the alpha multiply.
    SubsampleLumaFn subsample_luma;
    SubtractLumaAverageFn subtract_luma_average;
    PredictCflFn predict_cfl;
    // The source statistics terms of the candidate policy.
    SampleSumsFn sample_sums;

    // Filter
    CdefDirection (*cdef_find_dir)(ConstPlaneView block, BitDepth depth);
    void (*cdef_filter_block)(
        CdefFilterKind kind,
        PlaneView dst,
        ConstPlaneView in,
        CdefFilterParams const& params
    );
    void (*deblock_edge)(EdgeDirection dir, PlaneView edge, DeblockEdgeParams const& params);
    void (*ccso_filter_block)(
        PlaneView dst,
        ConstPlaneView luma,
        CcsoOffsets const& offsets,
        CcsoBlockParams const& params
    );
    void (*gdf_set_lap_and_cls_unit)(ConstPlaneView window, BitDepth depth, GdfFeatures const& out);
    void (*gdf_inference_unit)(
        ConstPlaneView window,
        BitDepth depth,
        int qp_idx,
        int ref_dst_idx,
        ConstGdfFeatures const& features,
        ResidualView err
    );
    void (*gdf_compensation_unit)(PlaneView rec, ConstResidualView err, BitDepth depth, int scale);
    void (*convolve_nonsep)(
        PlaneView dst,
        ConstPlaneView src,
        NonsepFilterConfig const& config,
        std::span<int16_t const> filter,
        BitDepth depth
    );
    void (*convolve_nonsep_dual)(
        PlaneView dst,
        ConstPlaneView src,
        ConstPlaneView src2,
        NonsepFilterConfig const& config,
        std::span<int16_t const> filter,
        BitDepth depth
    );
    void (*pc_wiener_classify)(
        ByteView classes,
        ConstPlaneView src,
        ConstByteView tskip,
        PcWienerQvalLut const& lut,
        BitDepth depth
    );
    void (*pc_wiener_filter)(
        PlaneView dst,
        ConstPlaneView src,
        ConstByteView classes,
        int set_index,
        BitDepth depth
    );

    void (*filter_add)(
        ConstPlaneView centre,
        ConstPlaneView predicted,
        FilterCountView count,
        FilterTotalView total,
        int block_weight,
        int strength
    );
    void (*filter_finish)(ConstFilterCountView count, ConstFilterTotalView total, PlaneView target);

    // Transform
    void (*forward_transform_2d)(
        ConstResidualView residual,
        std::span<Coeff> coeffs,
        ForwardTransformParams const& params
    );
    void (*inverse_transform_2d_add)(
        std::span<Coeff const> coeffs,
        PlaneView dest,
        Inverse2dParams const& params
    );
    SecondaryTransformFn forward_secondary_transform;
    SecondaryTransformFn inverse_secondary_transform;

    // Inter: the two passes of the sub-pixel filters (the second for a single or a compound
    // prediction), the combination of two compound predictions, and the two warp filters.
    void (*convolve_horizontal)(
        ConstPlaneView src,
        SubpelKernel kernel,
        InterIntermediateView dst,
        BitDepth depth
    );
    void (*convolve_vertical)(
        ConstInterIntermediateView src,
        SubpelKernel kernel,
        PlaneView dst,
        BitDepth depth
    );
    void (*convolve_vertical_compound)(
        ConstInterIntermediateView src,
        SubpelKernel kernel,
        InterPredView dst,
        BitDepth depth
    );
    void (*compound_average)(
        ConstInterPredView pred0,
        ConstInterPredView pred1,
        int weight,
        PlaneView dst,
        BitDepth depth
    );
    void (*blend_compound)(
        PlaneView dst,
        ConstInterPredView pred0,
        ConstInterPredView pred1,
        ConstMaskView mask,
        PlaneSubsampling mask_subsampling,
        BitDepth depth
    );
    void (*blend_inter_intra)(
        PlaneView dst,
        ConstPlaneView intra,
        ConstMaskView mask,
        PlaneSubsampling subsampling
    );
    void (*warp_affine)(
        ConstPlaneView ref,
        WarpModel const& model,
        WarpTarget const& target,
        InterRounding rounding
    );
    void (*warp_extended)(
        ConstPlaneView ref,
        WarpModel const& model,
        WarpTarget const& target,
        RefScale scale,
        std::span<WarpBox const> boxes,
        InterRounding rounding
    );

    // Refinement of a compound block (optical flow, refine-MV) and BAWP.
    OpflDifferenceFn opfl_difference;
    OpflGradientsFn opfl_gradients;
    RefinemvSadFn refinemv_sad;
    ApplyBawpFn apply_bawp;

    // The unified predictor of one kind.
    [[nodiscard]] IntraPredictFn intra_predictor(IntraPredictor predictor) const {
        return predict_intra[static_cast<size_t>(predictor)];
    }
};

// The kernels of `table` that `predict_intra_block` runs.
[[nodiscard]] inline IntraKernels intra_kernels(KernelTable const& table) {
    return {
        .predict = table.predict_intra,
        .directional =
            {
                .z1_idif = table.predict_directional_z1_idif,
                .z2_idif = table.predict_directional_z2_idif,
                .z3_idif = table.predict_directional_z3_idif,
            },
        .blend_ibp_z1 = table.blend_ibp_z1,
        .blend_ibp_z3 = table.blend_ibp_z3,
        .filter_edge = table.filter_intra_edge,
    };
}

// The sub-pixel passes of `table`, for `predict_inter` and `predict_inter_compound`, working
// in the caller's `workspace` when it has one.
[[nodiscard]] inline ConvolveKernels convolve_kernels(
    KernelTable const& table,
    InterWorkspace* workspace = nullptr
) {
    return {
        .horizontal = table.convolve_horizontal,
        .vertical = table.convolve_vertical,
        .vertical_compound = table.convolve_vertical_compound,
        .workspace = workspace,
    };
}

// The refinement kernels of `table`, for `RefinedCompoundBlock`.
[[nodiscard]] inline RefinementKernels refinement_kernels(KernelTable const& table) {
    return {
        .opfl_difference = table.opfl_difference,
        .opfl_gradients = table.opfl_gradients,
        .refinemv_sad = table.refinemv_sad,
    };
}

// The warp filters of `table`, for `warp_predict`.
[[nodiscard]] inline WarpKernels warp_kernels(KernelTable const& table) {
    return {.affine = table.warp_affine, .extended = table.warp_extended};
}

// The secondary transform kernels of `table`, for `forward_secondary_block` and
// `inverse_secondary_block`.
[[nodiscard]] inline SecondaryKernels secondary_kernels(KernelTable const& table) {
    return {
        .forward = table.forward_secondary_transform,
        .inverse = table.inverse_secondary_transform,
    };
}

// The CDEF kernels of `table`, for `cdef_filter_unit_rows`.
[[nodiscard]] inline CdefKernels cdef_kernels(KernelTable const& table) {
    return {.find_dir = table.cdef_find_dir, .filter_block = table.cdef_filter_block};
}

// The deblocking kernel of `table`, for `DeblockFrameParams`.
[[nodiscard]] inline DeblockKernels deblock_kernels(KernelTable const& table) {
    return {.edge = table.deblock_edge};
}

// The GDF kernels of `table`, for `GdfFrameParams`.
[[nodiscard]] inline GdfKernels gdf_kernels(KernelTable const& table) {
    return {
        .lap_and_cls = table.gdf_set_lap_and_cls_unit,
        .inference = table.gdf_inference_unit,
        .compensation = table.gdf_compensation_unit,
    };
}

// The CCSO kernel of `table`, for `CcsoFrame`.
[[nodiscard]] inline CcsoKernels ccso_kernels(KernelTable const& table) {
    return {.filter_block = table.ccso_filter_block};
}

// The restoration kernels of `table`, for `loop_restore_sb_rows`.
[[nodiscard]] inline RestorationKernels restoration_kernels(KernelTable const& table) {
    return {
        .convolve = table.convolve_nonsep,
        .convolve_dual = table.convolve_nonsep_dual,
        .classify = table.pc_wiener_classify,
        .pc_filter = table.pc_wiener_filter,
    };
}

// The table of one level. Valid for the whole program.
[[nodiscard]] KernelTable const& kernel_table(CpuLevel level);

// The highest level this machine runs, capped at `limit` and at the level the environment
// variable `cpu_level_variable` names, when it is set.
[[nodiscard]] CpuLevel selected_cpu_level(CpuLevel limit = CpuLevel::Avx512);

// The table of `selected_cpu_level(limit)`.
[[nodiscard]] KernelTable const& select_kernel_table(CpuLevel limit = CpuLevel::Avx512);

} // namespace nyav2
