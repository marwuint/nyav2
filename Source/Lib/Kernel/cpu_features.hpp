#pragma once

#include <cstddef>
#include <cstdint>
#include <string_view>

namespace nyav2 {

// Instruction-set levels a kernel can be written for, lowest first. A level includes every
// level below it. Append new levels at the end of their architecture's run.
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

// Highest level this machine runs.
[[nodiscard]] CpuLevel detect_cpu_level();

} // namespace nyav2
