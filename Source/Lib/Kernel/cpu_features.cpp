#include "Kernel/cpu_features.hpp"

namespace nyav2 {

CpuLevel detect_cpu_level() {
#ifdef __x86_64__
    __builtin_cpu_init();
    // GCC's builtin returns int, clang's returns bool. Both check that the OS saves the
    // vector state (XCR0) as well as the CPUID bits.
    // NOLINTBEGIN(readability-implicit-bool-conversion)
    bool const v3 = __builtin_cpu_supports("x86-64-v3") != 0;
    bool const v4 = __builtin_cpu_supports("x86-64-v4") != 0;
    // NOLINTEND(readability-implicit-bool-conversion)
    if (v4) {
        return CpuLevel::Avx512;
    }
    if (v3) {
        return CpuLevel::Avx2;
    }
#endif
    return CpuLevel::Scalar;
}

} // namespace nyav2
