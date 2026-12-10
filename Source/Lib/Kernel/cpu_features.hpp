#pragma once

#include <cstddef>
#include <cstdint>
#include <optional>
#include <string_view>

namespace nyav2 {

// Instruction-set levels a kernel can be written for, lowest first. A level includes every
// level below it. Append new levels at the end of their architecture's run.
//
// `Avx2` is the x86-64-v3 feature set (AVX2, BMI1, BMI2, FMA, LZCNT, MOVBE, F16C): the flags
// its variant files are built with (`avx2_args` in `Source/Lib/meson.build`) and what
// `detect_cpu_level` checks. `Avx512` is x86-64-v4 (AVX-512 F, BW, CD, DQ and VL): the flags of
// its variant files (`avx512_args`), and its table is the AVX2 one with the entries that have an
// AVX-512 variant replaced.
enum class CpuLevel : uint8_t {
    Scalar,
    Avx2,
    Avx512,
};

inline constexpr size_t cpu_level_count = 3;

[[nodiscard]] constexpr std::string_view cpu_level_name(CpuLevel level) {
    switch (level) {
    case CpuLevel::Scalar:
        return "scalar";
    case CpuLevel::Avx2:
        return "avx2";
    case CpuLevel::Avx512:
        break;
    }
    return "avx512";
}

// The level `cpu_level_name` gives `name`, or nothing.
[[nodiscard]] constexpr std::optional<CpuLevel> cpu_level_from_name(std::string_view name) {
    for (size_t i = 0; i < cpu_level_count; ++i) {
        auto const level = static_cast<CpuLevel>(i);
        if (cpu_level_name(level) == name) {
            return level;
        }
    }
    return std::nullopt;
}

// Highest level this machine runs.
[[nodiscard]] CpuLevel detect_cpu_level();

// The environment variable that caps the level for the whole process: `scalar`, `avx2` or
// `avx512`. Tests run with `NYAV2_CPU_LEVEL=scalar` to force every SIMD variant off.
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
