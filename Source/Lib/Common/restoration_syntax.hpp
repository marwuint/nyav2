#pragma once

#include "Globals/contracts.hpp"

#include <array>
#include <cstddef>
#include <cstdint>
#include <span>

// Loop restoration facts that the frame header (Bitstream) and the restoration unit syntax
// (Entropy) share: the restoration types and the coefficient code of the non-separable Wiener
// filter. AV2 spec 5.18.7.11, 5.20.2.1 and 5.20.10.6.

namespace nyav2 {

// FrameRestorationType and LrType, with the values of RESTORE_*.
enum class RestorationType : uint8_t {
    None = 0,
    PcWiener = 1,
    WienerNonsep = 2,
    Switchable = 3, // FrameRestorationType only
};

inline constexpr int wiener_ns_luma_coeffs = 16; // WIENER_NS_LUMA_COEFFS
inline constexpr int wiener_ns_chroma_coeffs = 18; // WIENER_NS_CHROMA_COEFFS
inline constexpr int wiener_ns_short_coeffs = 6; // WIENER_NS_SHORT_COEFFS
inline constexpr int wiener_ns_classes = 16; // WIENER_NS_CLASSES
inline constexpr int lr_bank_size = 4; // LR_BANK_SIZE

// The coefficients of one non-separable Wiener filter: the first 16 for luma, all 18 for
// chroma, in syntax order. Entries past the plane's count are 0.
using WienerNsCoeffs = std::array<int16_t, wiener_ns_chroma_coeffs>;

[[nodiscard]] constexpr int wiener_ns_coeff_count(bool const chroma) {
    return chroma ? wiener_ns_chroma_coeffs : wiener_ns_luma_coeffs;
}

// numSubsets of read_wienerns_filter.
[[nodiscard]] constexpr int wiener_ns_subset_count(bool const chroma) {
    return chroma ? 3 : 4;
}

// Wiener_Ns_Taps_Min and Wiener_Ns_Taps_K (5.20.2.1): coefficient j of a filter takes the values
// min to min + 2^k - 1.
inline constexpr auto wiener_ns_taps_min =
    std::to_array<std::array<int8_t, wiener_ns_chroma_coeffs>>({
        {-24, -24, -14, -14, -16, -16, -8, -8, -8, -8, -8, -8, -8, -8, -8, -8, -8, -8},
        {-24, -24, -14, -14, -16, -16, -16, -16, -16, -16, -8, -8, -8, -8, -8, -8, -8, -8},
    });
inline constexpr auto wiener_ns_taps_k =
    std::to_array<std::array<int8_t, wiener_ns_chroma_coeffs>>({
        {6, 6, 5, 5, 5, 5, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4},
        {6, 6, 5, 5, 5, 5, 5, 5, 5, 5, 4, 4, 4, 4, 4, 4, 4, 4},
    });

// Wiener_Ns_Taps_Present (5.20.10.6): the coefficients each subset signals.
inline constexpr std::array<std::array<std::array<uint8_t, wiener_ns_chroma_coeffs>, 4>, 2>
    wiener_ns_taps_present{
        std::to_array<std::array<uint8_t, wiener_ns_chroma_coeffs>>({
            {1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0},
            {1, 1, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0},
            {1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0},
            {1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0, 0},
        }),
        std::to_array<std::array<uint8_t, wiener_ns_chroma_coeffs>>({
            {1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0},
            {1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0},
            {1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1},
            {0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0},
        }),
};

// 2^k for a non-negative k.
[[nodiscard]] constexpr int pow2(int const k) NY_PRE(k >= 0 && k < 31) {
    return static_cast<int>(1U << static_cast<unsigned>(k));
}

[[nodiscard]] constexpr int wiener_ns_min(bool const chroma, int const j) {
    return wiener_ns_taps_min[chroma ? 1U : 0U][static_cast<size_t>(j)];
}

[[nodiscard]] constexpr int wiener_ns_k(bool const chroma, int const j) {
    return wiener_ns_taps_k[chroma ? 1U : 0U][static_cast<size_t>(j)];
}

// True when every coefficient lies in its range and the entries past the plane's count are 0.
[[nodiscard]] constexpr bool wiener_ns_coeffs_valid(
    bool const chroma,
    WienerNsCoeffs const& coeffs
) {
    for (int j = 0; j < wiener_ns_chroma_coeffs; ++j) {
        int const v = coeffs[static_cast<size_t>(j)];
        if (j >= wiener_ns_coeff_count(chroma)) {
            if (v != 0) {
                return false;
            }
            continue;
        }
        int const min = wiener_ns_min(chroma, j);
        if (v < min || v >= min + pow2(wiener_ns_k(chroma, j))) {
            return false;
        }
    }
    return true;
}

// The filter decode_tile puts in the first bank slot: the middle of every range.
[[nodiscard]] constexpr WienerNsCoeffs wiener_ns_default_filter(bool const chroma) {
    WienerNsCoeffs coeffs{};
    for (int j = 0; j < wiener_ns_coeff_count(chroma); ++j) {
        coeffs[static_cast<size_t>(j)] =
            static_cast<int16_t>(wiener_ns_min(chroma, j) + (pow2(wiener_ns_k(chroma, j)) / 2));
    }
    return coeffs;
}

// The subset a writer signals: the first whose absent coefficients are all 0. The last subset of
// each plane signals every coefficient, so there always is one.
[[nodiscard]] constexpr int wiener_ns_subset(bool const chroma, WienerNsCoeffs const& coeffs) {
    auto const& present = wiener_ns_taps_present[chroma ? 1U : 0U];
    int subset = 0;
    for (; subset < wiener_ns_subset_count(chroma) - 1; ++subset) {
        bool fits = true;
        for (size_t j = 0; j < coeffs.size(); ++j) {
            fits = fits && (present[static_cast<size_t>(subset)][j] != 0 || coeffs[j] == 0);
        }
        if (fits) {
            break;
        }
    }
    return subset;
}

// wiener_ns_uv_sym as a writer sets it: the chroma coefficient pairs from WIENER_NS_SHORT_COEFFS
// on are equal. Signalled only for chroma with a subset above 0.
[[nodiscard]] constexpr bool wiener_ns_symmetric(WienerNsCoeffs const& coeffs) {
    for (size_t j = wiener_ns_short_coeffs; j < wiener_ns_chroma_coeffs; j += 2) {
        if (coeffs[j] != coeffs[j + 1]) {
            return false;
        }
    }
    return true;
}

// recenter of a value v around a reference r, both in [0, n): the inverse of the spec's
// inverse_recenter as decode_unsigned_subexp_with_ref and decode_unsigned_4part apply it.
[[nodiscard]] constexpr int recenter_finite(int const n, int const r, int const v) NY_PRE(
    n > 0 && r >= 0 && r < n && v >= 0 && v < n
) {
    auto const recenter = [](int const ref, int const value) {
        if (value > 2 * ref) {
            return value;
        }
        return value >= ref ? (value - ref) * 2 : ((ref - value) * 2) - 1;
    };
    return 2 * r <= n ? recenter(r, v) : recenter(n - 1 - r, n - 1 - v);
}

} // namespace nyav2
