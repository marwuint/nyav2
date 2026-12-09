#include "Entropy/restoration_writer.hpp"

#include "Common/syntax_limits.hpp"
#include "Entropy/cdf.hpp"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <span>
#include <utility>

namespace nyav2 {

namespace {

[[nodiscard]] bool is_chroma(int const plane) {
    return plane > 0;
}

void write_flag(RangeEncoder& encoder, Cdf<2>& cdf, bool const value) {
    encoder.encode_symbol(value ? 1 : 0, std::span<CdfProb>(cdf), 2);
}

// decode_4part(6 - k) after recentering (5.20.10.6, decode_unsigned_4part): the part
// wiener_ns_base splits [0, 2^k) into 1/8, 1/8, 1/4 and 1/2, then wiener_ns_rem the offset in it.
void write_4part(RangeEncoder& encoder, FrameContext& fc, int const k, int const value) {
    int base = 3;
    while (base > 0 && value < pow2(k - 4 + base)) {
        --base;
    }
    int const bits = k - 4 + std::max(1, base);
    int const offset = base == 0 ? 0 : pow2(bits);
    encoder.encode_symbol(base, std::span<CdfProb>(fc.wienerns_4part_cdf[0]), 4);
    encoder.encode_bypass(static_cast<uint32_t>(value - offset), bits);
}

// The coefficients of a WienerNonsep unit without frame filters (read_wienerns_filter with
// readFrameFilters 0 and numClasses 1).
void write_wiener_ns(
    RangeEncoder& encoder,
    FrameContext& fc,
    WienerNsBank& bank,
    int const plane,
    WienerNsCoeffs const& coeffs,
    int const reference
) {
    bool const chroma = is_chroma(plane);
    WienerNsCoeffs const ref = bank.reference(plane, reference);
    bool const merged = ref == coeffs;
    encoder.encode_bypass(merged ? 1U : 0U, 1); // merged_param
    for (int k = 0; k < bank.size(plane) - 1; ++k) {
        encoder.encode_bypass(k == reference ? 1U : 0U, 1); // use_bank
        if (k == reference) {
            break;
        }
    }
    if (!merged) {
        int const subset = wiener_ns_subset(chroma, coeffs);
        int const subset_count = wiener_ns_subset_count(chroma);
        for (int s = 0; s < subset_count - 1; ++s) {
            write_flag(encoder, fc.wienerns_length_cdf[chroma ? 1U : 0U], s < subset);
            if (s >= subset) {
                break;
            }
        }
        bool const sym = chroma && subset > 0 && wiener_ns_symmetric(coeffs);
        if (chroma && subset > 0) {
            write_flag(encoder, fc.wienerns_uv_sym_cdf, sym);
        }
        auto const& present = wiener_ns_taps_present[chroma ? 1U : 0U][static_cast<size_t>(subset)];
        for (int j = 0; j < wiener_ns_coeff_count(chroma); ++j) {
            auto const at = static_cast<size_t>(j);
            if (present[at] != 0) {
                int const min = wiener_ns_min(chroma, j);
                int const k = wiener_ns_k(chroma, j);
                write_4part(
                    encoder,
                    fc,
                    k,
                    recenter_finite(pow2(k), ref[at] - min, coeffs[at] - min)
                );
            }
            if (sym && j >= wiener_ns_short_coeffs) {
                ++j;
            }
        }
    }
    bank.update(plane, merged, coeffs);
}

} // namespace

void WienerNsBank::reset() {
    for (size_t plane = 0; plane < planes_.size(); ++plane) {
        PlaneBank& bank = planes_[plane];
        bank.slots = {};
        bank.slots[0] = wiener_ns_default_filter(plane > 0);
        bank.ptr = 0;
        bank.size = 0;
    }
}

WienerNsCoeffs const& WienerNsBank::reference(int const plane, int const k) const {
    PlaneBank const& bank = planes_[static_cast<size_t>(plane)];
    return bank.slots[static_cast<size_t>((bank.ptr - k + lr_bank_size) % lr_bank_size)];
}

std::optional<int> WienerNsBank::find(int const plane, WienerNsCoeffs const& coeffs) const {
    for (int k = 0; k < max_reference(plane); ++k) {
        if (reference(plane, k) == coeffs) {
            return k;
        }
    }
    return std::nullopt;
}

void WienerNsBank::update(int const plane, bool const merged, WienerNsCoeffs const& coeffs) {
    PlaneBank& bank = planes_[static_cast<size_t>(plane)];
    if (merged) {
        bank.size = std::max(bank.size, 1);
        return;
    }
    if (bank.size < lr_bank_size) {
        bank.ptr = bank.size;
        ++bank.size;
    } else {
        bank.ptr = (bank.ptr + 1) % lr_bank_size;
    }
    bank.slots[static_cast<size_t>(bank.ptr)] = coeffs;
}

bool restoration_unit_codable(
    int const plane,
    RestorationUnitSyntax const& unit,
    WienerNsBank const& bank
) {
    using enum RestorationType;
    if (plane < 0 || plane > 2) {
        return false;
    }
    switch (unit.frame_type) {
    case PcWiener:
        if (unit.frame_filters_on || (unit.type != None && unit.type != PcWiener)) {
            return false;
        }
        break;
    case WienerNonsep:
        if (unit.type != None && unit.type != WienerNonsep) {
            return false;
        }
        break;
    case Switchable:
        if (unit.type == Switchable) {
            return false;
        }
        break;
    default:
        return false;
    }
    if (unit.type != WienerNonsep || unit.frame_filters_on) {
        return true;
    }
    bool const chroma = is_chroma(plane);
    if (std::cmp_not_equal(unit.coeffs.size(), wiener_ns_coeff_count(chroma))) {
        return false;
    }
    WienerNsCoeffs coeffs{};
    std::ranges::copy(unit.coeffs, coeffs.begin());
    return wiener_ns_coeffs_valid(chroma, coeffs) && unit.reference >= 0
           && unit.reference < bank.max_reference(plane);
}

void write_restoration_unit(
    RangeEncoder& encoder,
    FrameContext& fc,
    WienerNsBank& bank,
    int const plane,
    RestorationUnitSyntax const& unit
) {
    using enum RestorationType;
    switch (unit.frame_type) {
    case WienerNonsep:
        write_flag(encoder, fc.wienerns_restore_cdf, unit.type == WienerNonsep); // use_wiener_ns
        break;
    case PcWiener:
        write_flag(encoder, fc.pc_wiener_restore_cdf, unit.type == PcWiener); // use_pc_wiener
        break;
    default:
        // flex_restoration_type for tool 0 (RESTORE_NONE), then tool 1 (RESTORE_PC_WIENER);
        // RESTORE_WIENER_NONSEP is the type left when both are 0.
        for (int tool = 0; tool < static_cast<int>(Switchable) - 1; ++tool) {
            bool const found = static_cast<int>(unit.type) == tool;
            write_flag(
                encoder,
                fc.switchable_flex_restore_cdf[static_cast<size_t>(tool)]
                                              [static_cast<size_t>(plane)],
                found
            );
            if (found) {
                break;
            }
        }
        break;
    }
    if (unit.type == WienerNonsep && !unit.frame_filters_on) {
        WienerNsCoeffs coeffs{};
        std::ranges::copy(unit.coeffs, coeffs.begin());
        write_wiener_ns(encoder, fc, bank, plane, coeffs, unit.reference);
    }
}

RestorationUnitRange restoration_units_in_superblock(
    RestorationUnitArea const& area,
    int const mi_row,
    int const mi_col,
    int const sb_size_mi
) {
    int const unit = area.unit_size;
    // count_units_in_frame of the tile's size in the plane.
    auto const count = [unit](int const samples) {
        return std::max((samples + (unit / 2)) / unit, 1);
    };
    // The first unit that starts at or after a 4x4 position, relative to the tile.
    auto const first_at = [unit](int const mi, int const ss) {
        return ((mi * mi_size / pow2(ss)) + unit - 1) / unit;
    };
    int const unit_rows = count((area.mi_row_end - area.mi_row_start) * mi_size / pow2(area.ss_y));
    int const unit_cols = count((area.mi_col_end - area.mi_col_start) * mi_size / pow2(area.ss_x));
    int const row_offset = area.mi_row_start * mi_size / pow2(area.ss_y) / unit;
    int const col_offset = area.mi_col_start * mi_size / pow2(area.ss_x) / unit;
    int const r = mi_row - area.mi_row_start;
    int const c = mi_col - area.mi_col_start;
    return {
        .row_begin = row_offset + first_at(r, area.ss_y),
        .row_end = row_offset + std::min(unit_rows, first_at(r + sb_size_mi, area.ss_y)),
        .col_begin = col_offset + first_at(c, area.ss_x),
        .col_end = col_offset + std::min(unit_cols, first_at(c + sb_size_mi, area.ss_x)),
    };
}

} // namespace nyav2
