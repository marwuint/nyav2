#include "Kernel/cpu_features.hpp"

#include <cpuid.h>

#include <array>
#include <cstdint>
#include <cstring>
#include <string_view>

namespace nyav2 {

namespace {

// The vendor string of CPUID leaf 0, in the order EBX, EDX, ECX.
CpuVendor cpuid_vendor() {
    unsigned eax = 0;
    unsigned ebx = 0;
    unsigned ecx = 0;
    unsigned edx = 0;
    if (__get_cpuid(0, &eax, &ebx, &ecx, &edx) == 0) {
        return CpuVendor::Unknown;
    }
    std::array<char, 12> name{};
    std::memcpy(name.data(), &ebx, 4);
    std::memcpy(name.data() + 4, &edx, 4);
    std::memcpy(name.data() + 8, &ecx, 4);
    std::string_view const vendor(name.data(), name.size());
    if (vendor == "GenuineIntel") {
        return CpuVendor::Intel;
    }
    if (vendor == "AuthenticAMD") {
        return CpuVendor::Amd;
    }
    return CpuVendor::Unknown;
}

} // namespace

CpuDescription detect_cpu() {
    CpuDescription cpu{.arch = CpuArch::X86_64};
    __builtin_cpu_init();
    // GCC's builtin returns int, clang's returns bool. Both check that the OS saves the
    // vector state (XCR0) as well as the CPUID bits.
    // NOLINTBEGIN(readability-implicit-bool-conversion)
    if (__builtin_cpu_supports("x86-64-v3") != 0) {
        cpu.features.add(CpuFeature::X86_64_V3);
    }
    if (__builtin_cpu_supports("x86-64-v4") != 0) {
        cpu.features.add(CpuFeature::X86_64_V4);
    }
    // NOLINTEND(readability-implicit-bool-conversion)

    cpu.vendor = cpuid_vendor();
    unsigned eax = 0;
    unsigned ebx = 0;
    unsigned ecx = 0;
    unsigned edx = 0;
    if (__get_cpuid(1, &eax, &ebx, &ecx, &edx) != 0) {
        // The display family and model: the extended fields count only for the families that
        // use them (Intel's SDM, CPUID leaf 1; AMD's APM, the same).
        uint32_t const family = (eax >> 8U) & 0xfU;
        uint32_t const model = (eax >> 4U) & 0xfU;
        cpu.family = family == 0xfU ? family + ((eax >> 20U) & 0xffU) : family;
        cpu.model =
            family == 0x6U || family == 0xfU ? (((eax >> 16U) & 0xfU) << 4U) + model : model;
    }
    return cpu;
}

} // namespace nyav2
