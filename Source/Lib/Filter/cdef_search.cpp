#include "Filter/cdef_search.hpp"

#include <algorithm>

namespace nyav2 {

void cdef_pair_totals(
    std::span<uint64_t const> const luma,
    std::span<uint64_t const> const chroma,
    std::span<uint64_t const> const best,
    size_t const luma_count,
    size_t const chroma_count,
    std::span<uint64_t> const totals
) {
    for (size_t unit = 0; unit < best.size(); ++unit) {
        uint64_t const* const unit_luma = luma.data() + (unit * luma_count);
        uint64_t const* const unit_chroma = chroma.data() + (unit * chroma_count);
        uint64_t const limit = best[unit];
        for (size_t j = 0; j < luma_count; ++j) {
            uint64_t* const row = totals.data() + (j * chroma_count);
            for (size_t k = 0; k < chroma_count; ++k) {
                row[k] += std::min(limit, unit_luma[j] + unit_chroma[k]);
            }
        }
    }
}

} // namespace nyav2
