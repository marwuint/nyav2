// The kernels of the riscv64 levels and the riscv64 tunings. No level has a variant yet, so each
// table is its base's. The build compiles this file only when it builds those levels
// (`Source/Lib/Kernel/meson.build`).

#include "Kernel/kernel_registry.hpp"

#include <array>

namespace nyav2 {

namespace {

// A level starts as a copy of its base (`cpu_levels`) and replaces the entries it has variants
// for, one line per entry: `table.<entry> = <level>::<fn>;`.
constexpr KernelTable rvv_table = [] {
    KernelTable table = scalar_kernel_table;
    return table;
}();

constexpr std::array levels{
    LevelKernels{.level = CpuLevel::Rvv, .table = &rvv_table},
};

constexpr std::array<KernelTuning, 0> tunings{};

} // namespace

ArchKernels arch_kernels() {
    return {.levels = levels, .tunings = tunings};
}

} // namespace nyav2
