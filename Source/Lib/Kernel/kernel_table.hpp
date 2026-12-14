#pragma once

#include "Common/sample.hpp"
#include "Dsp/block_match.hpp"
#include "Dsp/distortion.hpp"
#include "Dsp/residual.hpp"
#include "Filter/ccso_block.hpp"
#include "Filter/cdef_block.hpp"
#include "Filter/cdef_search.hpp"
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
#include "Nn/nn_kernels.hpp"
#include "Quant/level_map_rate.hpp"
#include "Quant/qmatrix.hpp"
#include "Quant/quantize.hpp"
#include "Quant/rounding.hpp"
#include "Quant/tcq_block_search.hpp"
#include "Quant/tcq_search.hpp"
#include "Transform/forward_2d.hpp"
#include "Transform/inverse_2d.hpp"
#include "Transform/secondary.hpp"

#include <array>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <span>
#include <string_view>

namespace nyav2 {

// One function pointer per dispatched kernel. There is one immutable table per `CpuLevel`, and
// one per `KernelTuning`, passed down by reference; nothing mutable is global.
//
// Every variant of a kernel has the signature of its entry here and the same contract as the
// scalar version. A level that has no variant of its own inherits the entry of the level below.
struct KernelTable {
    uint32_t (*sad)(ConstPlaneView a, ConstPlaneView b);
    int64_t (*sse)(ConstPlaneView a, ConstPlaneView b);
    VarianceResult (*variance)(ConstPlaneView a, ConstPlaneView b, BitDepth depth);
    void (*hadamard_8x8)(ConstResidualView diff, std::span<Coeff> coeff);
    int (*satd)(std::span<Coeff const> coeff);
    // The SATD of a block of 8x8 tiles: `hadamard_8x8` and `satd` of each, summed.
    int64_t (*hadamard_satd)(ConstResidualView diff);
    uint32_t (*min_dc_v_h_satd)(
        ConstPlaneView source,
        Sample dc,
        std::span<Sample const> above,
        std::span<Sample const> left
    );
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
    void (*sad_row_16)(ConstPlaneView src, ConstPlaneView ref, std::span<uint32_t, 16> sads);
    uint32_t (*cell_bounds)(
        ConstPlaneView sums,
        std::span<uint16_t const, 16> source,
        uint32_t limit,
        std::span<uint16_t, 16> bounds
    );
    void (*sad_grid)(
        ConstPlaneView src,
        ConstPlaneView ref,
        int cell_rows,
        std::span<uint32_t> sads
    );
    // Cell SADs of several horizontally adjacent positions (Dsp/block_match.hpp).
    void (*sad_grid_row)(
        ConstPlaneView src,
        ConstPlaneView ref,
        int cell_rows,
        int positions,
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
    void (*tcq_block_candidates)(TcqBlockArgs const& args, TcqBlockScratch& scratch);
    void (*tcq_block_walk)(TcqBlockArgs const& args, TcqBlockScratch& scratch);
    CoeffError (*coeff_error)(std::span<Coeff const> coeff, std::span<Coeff const> dqcoeff);
    // Plain rounding (Quant/rounding.hpp): where a block ends, the rounded levels with and
    // without TCQ, and the TCQ indices of a block.
    int (*scan_end_scaled)(
        std::span<int64_t const> scaled,
        std::span<int16_t const> iscan,
        int64_t threshold
    );
    void (*round_plain_levels)(
        std::span<Coeff const> coeff,
        std::span<int64_t const> scaled,
        RoundingOffsets const& rounding,
        std::span<Coeff> out
    );
    void (*round_tcq_levels)(
        std::span<int64_t const> scaled,
        RoundingOffsets const& rounding,
        std::span<int32_t> level0,
        std::span<int32_t> level1
    );
    void (*tcq_indices)(
        std::span<Coeff const> levels,
        std::span<uint8_t const> quantizer,
        std::span<Coeff> out
    );
    // The rate of a block's levels from its level map (Entropy/level_map_rate.hpp).
    LevelMapRate (*level_map_rate)(
        LevelMapArgs const& args,
        std::span<uint8_t> levels,
        std::span<uint32_t> escapes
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
    DipMatrixFn dip_matrix;
    // Chroma from luma: the luma downsampling, its average removal and the alpha multiply.
    SubsampleLumaFn subsample_luma;
    SubtractLumaAverageFn subtract_luma_average;
    PredictCflFn predict_cfl;
    // The multi-hypothesis chroma prediction from the luma reference.
    PredictMhccpFn predict_mhccp;
    // The source statistics terms of the candidate policy.
    SampleSumsFn sample_sums;

    CdefDirection (*cdef_find_dir)(ConstPlaneView block, BitDepth depth);
    void (*cdef_filter_block)(
        CdefFilterKind kind,
        PlaneView dst,
        ConstPlaneView in,
        CdefFilterParams const& params
    );
    // The inner loop of the search for a frame's list of CDEF strengths.
    void (*cdef_pair_totals)(
        std::span<uint64_t const> luma,
        std::span<uint64_t const> chroma,
        std::span<uint64_t const> best,
        size_t luma_count,
        size_t chroma_count,
        std::span<uint64_t> totals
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
    uint64_t (*convolve_vertical_distortion)(
        ConstInterIntermediateView src,
        SubpelKernel kernel,
        ConstPlaneView original,
        BitDepth depth,
        SubpelMetric metric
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

    // Nn: the two inner loops of integer inference.
    int32_t (*nn_dot)(std::span<int16_t const> a, std::span<int16_t const> b);
    void (*nn_conv_row)(
        std::span<int32_t> acc,
        std::span<int16_t const> input,
        std::span<int16_t const> taps,
        int stride
    );
    // And of float inference, which no stream depends on bit for bit.
    float (*nn_dot_f32)(std::span<float const> a, std::span<float const> b);

    // The unified predictor of one kind.
    [[nodiscard]] IntraPredictFn intra_predictor(IntraPredictor predictor) const {
        return predict_intra[static_cast<size_t>(predictor)];
    }
};

// The inference kernels of `table`, for `run_integer` and `run_float`.
[[nodiscard]] inline NnKernels nn_kernels(KernelTable const& table) {
    return {
        .dot = table.nn_dot,
        .conv_row = table.nn_conv_row,
        .dot_f32 = table.nn_dot_f32,
    };
}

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
        .dip_matrix = table.dip_matrix,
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
[[nodiscard]] inline RefinementKernels refinement_kernels(
    KernelTable const& table,
    InterWorkspace* workspace = nullptr
) {
    return {
        .opfl_difference = table.opfl_difference,
        .opfl_gradients = table.opfl_gradients,
        .refinemv_sad = table.refinemv_sad,
        .convolve = convolve_kernels(table, workspace),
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

// The CDEF kernels of `table`, for `cdef_filter_unit_rows` and `cdef_search_unit`.
[[nodiscard]] inline CdefKernels cdef_kernels(KernelTable const& table) {
    return {
        .find_dir = table.cdef_find_dir,
        .filter_block = table.cdef_filter_block,
        .sse = table.sse,
    };
}

// The kernel of `table` for `choose_cdef`.
[[nodiscard]] inline CdefSearchKernels cdef_search_kernels(KernelTable const& table) {
    return {.pair_totals = table.cdef_pair_totals};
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

// A microarchitecture's change to one level's table. When `level` is chosen on a CPU it
// matches, the encoder runs `table` instead of the level's own: the level's table with single
// entries replaced by other variants the level runs (a 256-bit variant where the core's 512-bit
// ones are slower, for instance). Each architecture's registration file holds its tunings;
// see "Tuning" under "Kernel dispatch" in `Docs/architecture.md`.
struct KernelTuning {
    // The `cpu_tuning_variable` value that forces it.
    std::string_view name;
    CpuLevel level = CpuLevel::Scalar;
    CpuVendor vendor = CpuVendor::Unknown;
    uint32_t family = 0;
    // The models it matches, both included.
    uint32_t first_model = 0;
    uint32_t last_model = 0;
    KernelTable const* table = nullptr;

    [[nodiscard]] constexpr bool matches(CpuDescription const& cpu) const {
        return cpu.vendor == vendor && cpu.family == family && cpu.model >= first_model
               && cpu.model <= last_model;
    }
};

// The tunings of the build's architecture. Valid for the whole program.
[[nodiscard]] std::span<KernelTuning const> kernel_tunings();

// The table of one level: the one its architecture registers, or its base's when the build has
// none for it (a level of another architecture has the scalar table). Valid for the whole
// program.
[[nodiscard]] KernelTable const& kernel_table(CpuLevel level);

// What the caller asks of `choose_kernels`.
struct KernelRequest {
    // Only levels this one includes. None: any level the CPU runs.
    std::optional<CpuLevel> cap = std::nullopt;
    // None: the tuning that matches the CPU, if any. A name: that tuning when it is of the
    // chosen level, whatever the CPU; a name no tuning has (`none`): no tuning.
    std::optional<std::string_view> tuning = std::nullopt;
};

struct KernelChoice {
    CpuLevel level = CpuLevel::Scalar;
    // Null when the level's own table runs.
    KernelTuning const* tuning = nullptr;
    KernelTable const* table = nullptr;
};

// The deepest level that `cpu` runs and the request allows, and the first of `tunings` for that
// level that the request names or, when it names none, that matches `cpu`. Reads nothing but
// its arguments.
[[nodiscard]] KernelChoice choose_kernels(
    CpuDescription const& cpu,
    KernelRequest const& request,
    std::span<KernelTuning const> tunings = kernel_tunings()
);

// The environment variable that forces a tuning by name, or turns tuning off (`none`).
inline constexpr char const* cpu_tuning_variable = "NYAV2_CPU_TUNING";

// The request that the values of `cpu_level_variable` and `cpu_tuning_variable` make (null
// when unset; empty is unset too), under the encoder's own cap `limit`. The lower of two caps
// wins; caps of two architectures allow only the scalar level.
[[nodiscard]] constexpr KernelRequest kernel_request(
    std::optional<CpuLevel> limit,
    char const* level,
    char const* tuning
) {
    std::optional<CpuLevel> cap = cpu_level_cap(level);
    if (limit.has_value()) {
        cap = cap.has_value() ? cpu_level_meet(*cap, *limit) : *limit;
    }
    std::optional<std::string_view> name;
    if (tuning != nullptr && *tuning != '\0') {
        name = tuning;
    }
    return {.cap = cap, .tuning = name};
}

// `choose_kernels` for this machine (`detect_cpu`) and the environment's request under `limit`.
[[nodiscard]] KernelChoice select_kernels(std::optional<CpuLevel> limit = std::nullopt);

// The table of `select_kernels(limit)`.
[[nodiscard]] KernelTable const& select_kernel_table(std::optional<CpuLevel> limit = std::nullopt);

} // namespace nyav2
