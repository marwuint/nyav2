#include "Kernel/cpu_features.hpp"

namespace nyav2 {

// A build with no SIMD level sees no architecture, so only the scalar level runs.
CpuDescription detect_cpu() {
    return {};
}

} // namespace nyav2
