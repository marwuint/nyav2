#include "Kernel/cpu_features.hpp"

#include <sys/auxv.h>

#include <cstdint>

namespace nyav2 {

namespace {

// The bits of the kernel's `asm/hwcap.h`, defined here so that an older libc header does not
// hide a feature (SVT-AV1 and dav1d do the same).
constexpr unsigned long hwcap_asimd = 1UL << 1U;
constexpr unsigned long hwcap_cpuid = 1UL << 11U;
constexpr unsigned long hwcap2_sve2 = 1UL << 1U;

constexpr uint64_t implementer_arm = 0x41;

// `MIDR_EL1` is an EL1 register. Linux traps and emulates the read from EL0 and says so with
// `HWCAP_CPUID`; without that bit the instruction raises SIGILL.
uint64_t read_midr() {
    uint64_t midr = 0;
    asm volatile("mrs %0, midr_el1" : "=r"(midr)); // NOLINT(hicpp-no-assembler)
    return midr;
}

} // namespace

CpuDescription detect_cpu() {
    CpuDescription cpu{.arch = CpuArch::Aarch64};
    unsigned long const hwcap = getauxval(AT_HWCAP);
    unsigned long const hwcap2 = getauxval(AT_HWCAP2);
    if ((hwcap & hwcap_asimd) != 0) {
        cpu.features.add(CpuFeature::Neon);
    }
    if ((hwcap2 & hwcap2_sve2) != 0) {
        cpu.features.add(CpuFeature::Sve2);
    }
    if ((hwcap & hwcap_cpuid) != 0) {
        uint64_t const midr = read_midr();
        if (((midr >> 24U) & 0xffU) == implementer_arm) {
            cpu.vendor = CpuVendor::Arm;
        }
        cpu.model = static_cast<uint32_t>((midr >> 4U) & 0xfffU);
    }
    return cpu;
}

} // namespace nyav2
