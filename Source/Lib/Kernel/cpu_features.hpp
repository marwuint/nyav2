#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <initializer_list>
#include <optional>
#include <string_view>

namespace nyav2 {

// The architectures that have SIMD levels, by the name meson gives their `cpu_family`. `None`
// is a build or a host with no SIMD level: the scalar kernels only.
enum class CpuArch : uint8_t {
    None,
    X86,
    Aarch64,
    Riscv64,
};

[[nodiscard]] constexpr std::string_view cpu_arch_name(CpuArch arch) {
    switch (arch) {
    case CpuArch::None:
        return "none";
    case CpuArch::X86:
        return "x86_64";
    case CpuArch::Aarch64:
        return "aarch64";
    case CpuArch::Riscv64:
        break;
    }
    return "riscv64";
}

// What a CPU reports that a level needs. The detection of each architecture
// (`Kernel/cpu_features_<arch>.cpp`) sets the bits it can see.
enum class CpuFeature : uint8_t {
    // x86-64-v3: AVX2, BMI1, BMI2, FMA, LZCNT, MOVBE and F16C, with the OS saving the AVX state.
    X86V3,
    // x86-64-v4: v3 and AVX-512 F, BW, CD, DQ and VL, with the OS saving the AVX-512 state.
    X86V4,
    // AArch64 Advanced SIMD (`AT_HWCAP` `HWCAP_ASIMD`; every Linux AArch64 CPU has it).
    Neon,
    // AArch64 SVE2 (`AT_HWCAP2` `HWCAP2_SVE2`).
    Sve2,
    // RISC-V V extension 1.0 (`riscv_hwprobe` `RISCV_HWPROBE_IMA_V`).
    Rvv,
};

// A set of `CpuFeature`s.
struct CpuFeatures {
    uint32_t bits = 0;

    constexpr CpuFeatures() = default;

    constexpr CpuFeatures(std::initializer_list<CpuFeature> features) {
        for (CpuFeature const feature : features) {
            add(feature);
        }
    }

    constexpr void add(CpuFeature feature) {
        bits |= 1U << static_cast<unsigned>(feature);
    }

    [[nodiscard]] constexpr bool contains(CpuFeatures other) const {
        return (bits & other.bits) == other.bits;
    }

    friend constexpr bool operator==(CpuFeatures, CpuFeatures) = default;
};

// The vendors a tuning can name. Add one when a tuning needs it, with its detection.
enum class CpuVendor : uint8_t {
    Unknown,
    Intel,
    Amd,
    // AArch64 `MIDR_EL1` implementer 0x41 (Cortex and Neoverse cores).
    Arm,
};

// The CPU the encoder runs on: what selects the level and the tuning (`choose_kernels` in
// `Kernel/kernel_table.hpp`). Tests build one by hand to force a level or a tuning.
struct CpuDescription {
    CpuArch arch = CpuArch::None;
    // GCC's -Wmissing-field-initializers wants the initializer: designated initializers leave
    // it out.
    CpuFeatures features{}; // NOLINT(readability-redundant-member-init)
    CpuVendor vendor = CpuVendor::Unknown;
    // x86-64: the display family and model of CPUID leaf 1 (Zen 5 is family 0x1a). AArch64:
    // family 0 and the `MIDR_EL1` part number (Neoverse V2 is 0xd4f). 0 where the OS does not
    // tell.
    uint32_t family = 0;
    uint32_t model = 0;
};

// This machine, as far as the build's architecture can see it. In a build with no SIMD level
// (`-Dsimd=false`, or a host meson knows no levels for) it is `{}`: no architecture, no
// features. Defined in `Kernel/cpu_features_<arch>.cpp`.
[[nodiscard]] CpuDescription detect_cpu();

// Instruction-set levels a kernel can be written for. Each one is described in `cpu_levels`.
// The order is that of `cpu_levels` and means nothing else: compare levels with
// `cpu_level_includes`, never with `<`.
enum class CpuLevel : uint8_t {
    Scalar,
    Avx2,
    Avx512,
    Neon,
    Sve2,
    Rvv,
};

// One level. Its name is everything the build calls it by: the `NYAV2_CPU_LEVEL` value, the
// variants' namespace `nyav2::<name>`, their files `<file>_<name>.cpp`, the source list
// `nyav2_<name>_sources` and the library `nyav2_<name>` with the compiler flags that
// `simd_levels` in `Source/Lib/meson.build` gives it (`kernel_table_test` checks that the two
// lists agree).
struct CpuLevelInfo {
    CpuLevel level;
    std::string_view name;
    CpuArch arch;
    // The level whose table this one copies, and that a CPU must run too: `Scalar` for the
    // first level of an architecture.
    CpuLevel base;
    // What the CPU must report, beyond what `base` needs.
    CpuFeatures required;
};

// Every level, in `CpuLevel` order. A scalable-vector level (SVE2, RVV) has a vector length
// only known at run time: no kernel signature and no table entry may assume a width.
inline constexpr std::array cpu_levels{
    CpuLevelInfo{
        .level = CpuLevel::Scalar,
        .name = "scalar",
        .arch = CpuArch::None,
        .base = CpuLevel::Scalar,
        .required = {},
    },
    CpuLevelInfo{
        .level = CpuLevel::Avx2,
        .name = "avx2",
        .arch = CpuArch::X86,
        .base = CpuLevel::Scalar,
        .required = {CpuFeature::X86V3},
    },
    CpuLevelInfo{
        .level = CpuLevel::Avx512,
        .name = "avx512",
        .arch = CpuArch::X86,
        .base = CpuLevel::Avx2,
        .required = {CpuFeature::X86V4},
    },
    CpuLevelInfo{
        .level = CpuLevel::Neon,
        .name = "neon",
        .arch = CpuArch::Aarch64,
        .base = CpuLevel::Scalar,
        .required = {CpuFeature::Neon},
    },
    CpuLevelInfo{
        .level = CpuLevel::Sve2,
        .name = "sve2",
        .arch = CpuArch::Aarch64,
        .base = CpuLevel::Neon,
        .required = {CpuFeature::Sve2},
    },
    CpuLevelInfo{
        .level = CpuLevel::Rvv,
        .name = "rvv",
        .arch = CpuArch::Riscv64,
        .base = CpuLevel::Scalar,
        .required = {CpuFeature::Rvv},
    },
};

inline constexpr size_t cpu_level_count = cpu_levels.size();

[[nodiscard]] constexpr CpuLevelInfo const& cpu_level_info(CpuLevel level) {
    return cpu_levels[static_cast<size_t>(level)];
}

// Each level is at its own index, builds on a level listed before it (so every chain of bases
// ends at `Scalar`), and on one of its own architecture or on `Scalar`.
static_assert([] {
    CpuLevelInfo const& scalar = cpu_levels[0];
    if (scalar.level != CpuLevel::Scalar || scalar.arch != CpuArch::None
        || scalar.base != CpuLevel::Scalar) {
        return false;
    }
    for (size_t i = 1; i < cpu_level_count; ++i) {
        CpuLevelInfo const& info = cpu_levels[i];
        CpuLevelInfo const& base = cpu_level_info(info.base);
        if (static_cast<size_t>(info.level) != i || info.arch == CpuArch::None
            || static_cast<size_t>(info.base) >= i
            || (info.base != CpuLevel::Scalar && base.arch != info.arch)) {
            return false;
        }
    }
    return true;
}());

[[nodiscard]] constexpr std::string_view cpu_level_name(CpuLevel level) {
    return cpu_level_info(level).name;
}

// The level `cpu_level_name` gives `name`, or nothing.
[[nodiscard]] constexpr std::optional<CpuLevel> cpu_level_from_name(std::string_view name) {
    for (CpuLevelInfo const& info : cpu_levels) {
        if (info.name == name) {
            return info.level;
        }
    }
    return std::nullopt;
}

// Whether `inner` is `level` or on its chain of bases: a CPU that runs `level` runs `inner`,
// and a cap of `level` allows `inner`.
[[nodiscard]] constexpr bool cpu_level_includes(CpuLevel level, CpuLevel inner) {
    for (CpuLevel l = level;; l = cpu_level_info(l).base) {
        if (l == inner) {
            return true;
        }
        if (l == CpuLevel::Scalar) {
            return false;
        }
    }
}

// The number of levels below `level` on its chain: 0 for `Scalar`.
[[nodiscard]] constexpr int cpu_level_depth(CpuLevel level) {
    int depth = 0;
    for (CpuLevel l = level; l != CpuLevel::Scalar; l = cpu_level_info(l).base) {
        ++depth;
    }
    return depth;
}

// The highest level both caps allow: `a` itself or the first level on its chain that `b`
// includes. `Scalar` for caps of two architectures.
[[nodiscard]] constexpr CpuLevel cpu_level_meet(CpuLevel a, CpuLevel b) {
    CpuLevel l = a;
    while (!cpu_level_includes(b, l)) {
        l = cpu_level_info(l).base;
    }
    return l;
}

// Whether `cpu` runs `level`: the level is of its architecture and it reports every feature
// the level and its bases need.
[[nodiscard]] constexpr bool cpu_runs(CpuDescription const& cpu, CpuLevel level) {
    for (CpuLevel l = level; l != CpuLevel::Scalar; l = cpu_level_info(l).base) {
        CpuLevelInfo const& info = cpu_level_info(l);
        if (info.arch != cpu.arch || !cpu.features.contains(info.required)) {
            return false;
        }
    }
    return true;
}

// The environment variable that caps the level for the whole process: a level name. Tests run
// with `NYAV2_CPU_LEVEL=scalar` to force every SIMD variant off.
inline constexpr char const* cpu_level_variable = "NYAV2_CPU_LEVEL";

// The cap a value of `cpu_level_variable` sets: none when the variable is unset (null) or
// empty, the named level, and `Scalar` for any other value, so that a misspelt cap turns the
// variants off rather than leaving them on.
[[nodiscard]] constexpr std::optional<CpuLevel> cpu_level_cap(char const* value) {
    if (value == nullptr || *value == '\0') {
        return std::nullopt;
    }
    return cpu_level_from_name(value).value_or(CpuLevel::Scalar);
}

} // namespace nyav2
