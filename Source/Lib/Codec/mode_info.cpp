#include "Codec/mode_info.hpp"

#include <algorithm>

namespace nyav2 {

ModeInfoGrid::ModeInfoGrid(int mi_rows, int mi_cols)
    : mi_rows_(mi_rows)
    , mi_cols_(mi_cols) {
    size_t const cells = static_cast<size_t>(mi_rows) * static_cast<size_t>(mi_cols);
    for (size_t group = 0; group < plane_group_count; ++group) {
        records_[group].resize(cells);
        owner_[group].assign(cells, unset);
    }
}

void ModeInfoGrid::reset() {
    for (std::vector<uint32_t>& owner : owner_) {
        std::ranges::fill(owner, unset);
    }
}

BlockModeInfo& ModeInfoGrid::place(PlaneGroup group, BlockRect rect) {
    auto const g = static_cast<size_t>(group);
    size_t const origin = cell(rect.mi_row, rect.mi_col);
    int const row_end = std::min(rect.mi_row + rect.height_mi(), mi_rows_);
    int const col_end = std::min(rect.mi_col + rect.width_mi(), mi_cols_);
    for (int row = rect.mi_row; row < row_end; ++row) {
        auto const first = owner_[g].begin() + static_cast<ptrdiff_t>(cell(row, rect.mi_col));
        std::fill_n(first, col_end - rect.mi_col, static_cast<uint32_t>(origin));
    }
    BlockModeInfo& info = records_[g][origin];
    info = {};
    info.mi_row = static_cast<uint16_t>(rect.mi_row);
    info.mi_col = static_cast<uint16_t>(rect.mi_col);
    info.size = rect.size;
    return info;
}

BlockModeInfo const* ModeInfoGrid::find(PlaneGroup group, int mi_row, int mi_col) const {
    if (mi_row < 0 || mi_row >= mi_rows_ || mi_col < 0 || mi_col >= mi_cols_) {
        return nullptr;
    }
    auto const g = static_cast<size_t>(group);
    uint32_t const origin = owner_[g][cell(mi_row, mi_col)];
    return origin == unset ? nullptr : &records_[g][origin];
}

} // namespace nyav2
