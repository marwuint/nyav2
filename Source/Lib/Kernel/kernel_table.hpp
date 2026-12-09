#pragma once

#include "Common/sample.hpp"
#include "Dsp/distortion.hpp"
#include "Filter/cdef_block.hpp"
#include "Filter/deblock_kernels.hpp"
#include "Intra/intra_predictors.hpp"
#include "Kernel/cpu_features.hpp"
#include "Transform/forward_2d.hpp"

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
    void (*hadamard_8x8)(ConstResidualView diff, std::span<int32_t> coeff);
    int (*satd)(std::span<int32_t const> coeff);

    // Intra
    void (*predict_dc)(
        PlaneView dst,
        std::span<Sample const> above,
        std::span<Sample const> left,
        BitDepth depth
    );
    void (*predict_smooth)(
        PlaneView dst,
        std::span<Sample const> above,
        std::span<Sample const> left,
        BitDepth depth
    );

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
        std::span<int> coeffs,
        ForwardTransformParams const& params
    );
};

// The table of one level. Valid for the whole program.
[[nodiscard]] KernelTable const& kernel_table(CpuLevel level);

// The table of the highest level this machine runs, capped at `max_level`.
[[nodiscard]] KernelTable const& select_kernel_table(CpuLevel max_level = CpuLevel::Avx512);

} // namespace nyav2
