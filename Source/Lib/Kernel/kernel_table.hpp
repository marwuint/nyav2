#pragma once

#include "Common/sample.hpp"
#include "Dsp/block_match.hpp"
#include "Dsp/distortion.hpp"
#include "Filter/cdef_block.hpp"
#include "Filter/deblock_kernels.hpp"
#include "Inter/blend.hpp"
#include "Inter/convolve.hpp"
#include "Inter/inter_types.hpp"
#include "Inter/interp_filters.hpp"
#include "Inter/masks.hpp"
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

// The table of one level. Valid for the whole program.
[[nodiscard]] KernelTable const& kernel_table(CpuLevel level);

// The highest level this machine runs, capped at `limit` and at the level the environment
// variable `cpu_level_variable` names, when it is set.
[[nodiscard]] CpuLevel selected_cpu_level(CpuLevel limit = CpuLevel::Avx512);

// The table of `selected_cpu_level(limit)`.
[[nodiscard]] KernelTable const& select_kernel_table(CpuLevel limit = CpuLevel::Avx512);

} // namespace nyav2
