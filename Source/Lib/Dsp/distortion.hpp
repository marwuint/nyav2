// Copyright (c) 2021, Alliance for Open Media. All rights reserved.
// SPDX-License-Identifier: BSD-3-Clause-Clear
// Derived from avm: avm_dsp/sad.c, avm_dsp/sse.c, avm_dsp/variance.c

#pragma once

#include "Common/sample.hpp"

#include <cstdint>

namespace nyav2 {

struct VarianceResult {
    uint32_t variance = 0;
    uint32_t sse = 0;
};

// Sum of absolute differences (avm_highbd_sadWxH_c for any W and H).
[[nodiscard]] uint32_t sad(ConstPlaneView a, ConstPlaneView b) NY_PRE(
    a.width == b.width && a.height == b.height
);

// Sum of squared differences (avm_highbd_sse_c).
[[nodiscard]] int64_t sse(ConstPlaneView a, ConstPlaneView b) NY_PRE(
    a.width == b.width && a.height == b.height
);

// Variance and SSE of the difference, scaled down to 8-bit range the way
// avm_highbd_{8,10,12}_varianceWxH_c does.
[[nodiscard]] VarianceResult variance(ConstPlaneView a, ConstPlaneView b, BitDepth depth) NY_PRE(
    a.width == b.width && a.height == b.height
) NY_PRE(a.width > 0 && a.height > 0);

} // namespace nyav2
