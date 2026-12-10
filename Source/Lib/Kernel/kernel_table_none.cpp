// A build with no SIMD level (`-Dsimd=false`, or an architecture with no levels in
// `cpu_levels`): every level has the scalar table, and there are no tunings.

#include "Kernel/kernel_registry.hpp"

namespace nyav2 {

ArchKernels arch_kernels() {
    return {};
}

} // namespace nyav2
