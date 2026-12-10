#include "Kernel/kernel_table.hpp"

#include "Kernel/cpu_features.hpp"
#include "Kernel/kernel_registry.hpp"

#include <cstdlib>
#include <optional>
#include <span>

namespace nyav2 {

std::span<KernelTuning const> kernel_tunings() {
    return arch_kernels().tunings;
}

KernelTable const& kernel_table(CpuLevel level) {
    ArchKernels const arch = arch_kernels();
    for (CpuLevel l = level; l != CpuLevel::Scalar; l = cpu_level_info(l).base) {
        for (LevelKernels const& registered : arch.levels) {
            if (registered.level == l) {
                return *registered.table;
            }
        }
    }
    return scalar_kernel_table;
}

KernelChoice choose_kernels(
    CpuDescription const& cpu,
    KernelRequest const& request,
    std::span<KernelTuning const> tunings
) {
    CpuLevel best = CpuLevel::Scalar;
    for (CpuLevelInfo const& info : cpu_levels) {
        bool const allowed =
            !request.cap.has_value() || cpu_level_includes(*request.cap, info.level);
        if (allowed && cpu_runs(cpu, info.level)
            && cpu_level_depth(info.level) > cpu_level_depth(best)) {
            best = info.level;
        }
    }
    KernelChoice choice{.level = best, .tuning = nullptr, .table = &kernel_table(best)};
    for (KernelTuning const& tuning : tunings) {
        bool const wanted =
            request.tuning.has_value() ? tuning.name == *request.tuning : tuning.matches(cpu);
        if (tuning.level == best && wanted) {
            choice.tuning = &tuning;
            choice.table = tuning.table;
            break;
        }
    }
    return choice;
}

KernelChoice select_kernels(std::optional<CpuLevel> limit) {
    // Read when an encoder starts, before it starts threads; nothing here sets the environment.
    char const* const level = std::getenv(cpu_level_variable); // NOLINT(concurrency-mt-unsafe)
    char const* const tuning = std::getenv(cpu_tuning_variable); // NOLINT(concurrency-mt-unsafe)
    return choose_kernels(detect_cpu(), kernel_request(limit, level, tuning));
}

KernelTable const& select_kernel_table(std::optional<CpuLevel> limit) {
    return *select_kernels(limit).table;
}

} // namespace nyav2
