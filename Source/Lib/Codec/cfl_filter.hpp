#pragma once

#include "Common/picture.hpp"
#include "Intra/cfl.hpp"
#include "Kernel/kernel_table.hpp"

namespace nyav2 {

// AV2 spec 5.4.5. Select the sequence's shared CfL, MHCCP and restoration filter
// on the first input picture. Flat or unsubsampled inputs keep index zero.
[[nodiscard]] CflFilter choose_cfl_filter(
    Picture const& source,
    BitDepth depth,
    KernelTable const& kernels
);

} // namespace nyav2
