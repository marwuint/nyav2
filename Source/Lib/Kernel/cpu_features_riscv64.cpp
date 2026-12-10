#include "Kernel/cpu_features.hpp"

#include <sys/syscall.h>
#include <unistd.h>

#include <array>
#include <cstdint>

namespace nyav2 {

namespace {

// `riscv_hwprobe` (Linux 6.4), called directly so that no libc wrapper is needed. The key and
// the bit are from the kernel's `asm/hwprobe.h`.
struct HwprobePair {
    int64_t key;
    uint64_t value;
};

constexpr long nr_riscv_hwprobe = 258;
constexpr int64_t key_ima_ext_0 = 4;
constexpr uint64_t ima_v = 1ULL << 2U;

} // namespace

// Vendor, architecture and implementation ids (keys 0 to 2 of the same call) are where a
// RISC-V tuning would read the core from.
CpuDescription detect_cpu() {
    CpuDescription cpu{.arch = CpuArch::Riscv64};
    std::array<HwprobePair, 1> pairs{{{.key = key_ima_ext_0, .value = 0}}};
    // NOLINTNEXTLINE(cppcoreguidelines-pro-type-vararg)
    long const done = syscall(nr_riscv_hwprobe, pairs.data(), pairs.size(), 0, nullptr, 0);
    // A key the kernel does not know comes back as -1.
    if (done == 0 && pairs[0].key == key_ima_ext_0 && (pairs[0].value & ima_v) != 0) {
        cpu.features.add(CpuFeature::Rvv);
    }
    return cpu;
}

} // namespace nyav2
