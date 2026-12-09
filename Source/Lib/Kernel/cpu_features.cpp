#include "Kernel/cpu_features.hpp"

namespace nyav2 {

CpuLevel detect_cpu_level() {
#ifdef __x86_64__
    __builtin_cpu_init();
    // GCC's builtin returns int, clang's returns bool.
    // NOLINTBEGIN(readability-implicit-bool-conversion)
    bool const avx512 =
        __builtin_cpu_supports("avx512f") != 0 && __builtin_cpu_supports("avx512bw") != 0
        && __builtin_cpu_supports("avx512dq") != 0 && __builtin_cpu_supports("avx512vl") != 0;
    bool const avx2 = __builtin_cpu_supports("avx2") != 0;
    // NOLINTEND(readability-implicit-bool-conversion)
    // The AVX-512 level means the subset SVT-AV1 targets: F, BW, DQ and VL.
    if (avx512) {
        return CpuLevel::Avx512;
    }
    if (avx2) {
        return CpuLevel::Avx2;
    }
#endif
    return CpuLevel::Scalar;
}

} // namespace nyav2
