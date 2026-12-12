#pragma once

#include "Common/sample.hpp"
#include "Kernel/kernel_table.hpp"

namespace nyav2 {

// AV2 spec 5.4.5. The edge filter and IBP interact in directional prediction
// (7.13.2.7), so compare the four settings jointly.
struct IntraEdges {
    bool ibp = true;
    bool filter = true;

    friend constexpr bool operator==(IntraEdges, IntraEdges) = default;
};

[[nodiscard]] IntraEdges choose_intra_edges(
    ConstPlaneView luma,
    BitDepth depth,
    KernelTable const& kernels
);

} // namespace nyav2
