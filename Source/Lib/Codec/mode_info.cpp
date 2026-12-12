#include "Codec/mode_info.hpp"

#include "Codec/warp_search.hpp"

#include <algorithm>
#include <cstdlib>
#include <memory>
#include <optional>

namespace nyav2 {

namespace {

ZeroedPages allocate_pages(size_t bytes) {
    std::optional<ZeroedPages> pages = ZeroedPages::allocate(bytes);
    if (!pages) {
        // As a failed vector allocation would.
        std::abort();
    }
    return *std::move(pages);
}

} // namespace

ModeInfoGrid::ModeInfoGrid(int mi_rows, int mi_cols)
    : mi_rows_(mi_rows)
    , mi_cols_(mi_cols) {
    size_t const cells = static_cast<size_t>(mi_rows) * static_cast<size_t>(mi_cols);
    record_pages_ = allocate_pages(plane_group_count * cells * sizeof(BlockModeInfo));
    for (size_t group = 0; group < plane_group_count; ++group) {
        std::byte* const first = record_pages_.data() + (group * cells * sizeof(BlockModeInfo));
        records_[group] = {std::start_lifetime_as_array<BlockModeInfo>(first, cells), cells};
        owner_[group].assign(cells, unset);
    }
    motion_pages_ = allocate_pages(cells * sizeof(MvRefBlock));
    motion_ = {std::start_lifetime_as_array<MvRefBlock>(motion_pages_.data(), cells), cells};
    motion_units_.resize(cells);
    size_t const positions =
        static_cast<size_t>((mi_rows + 1) / 2) * static_cast<size_t>((mi_cols + 1) / 2);
    refined_pages_ = allocate_pages(positions * sizeof(std::array<Mv, 2>));
    refined_ = {
        std::start_lifetime_as_array<std::array<Mv, 2>>(refined_pages_.data(), positions),
        positions,
    };
}

void ModeInfoGrid::reset() {
    for (std::vector<uint32_t>& owner : owner_) {
        std::ranges::fill(owner, unset);
    }
    std::ranges::fill(motion_units_, MvRefUnit{});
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
    if (group == PlaneGroup::Luma) {
        motion_[origin] = {
            .mi_row = rect.mi_row,
            .mi_col = rect.mi_col,
            .size = rect.size,
            .ref_frame = {RefFrame::Intra, RefFrame::None},
        };
        for (int row = rect.mi_row; row < row_end; ++row) {
            auto const first =
                motion_units_.begin() + static_cast<ptrdiff_t>(cell(row, rect.mi_col));
            std::fill_n(
                first,
                col_end - rect.mi_col,
                MvRefUnit{.block = static_cast<int32_t>(origin)}
            );
        }
    }
    return info;
}

MvRefGrid ModeInfoGrid::mv_ref_grid() const {
    return {
        .blocks = motion_,
        .units = motion_units_,
        .stride = mi_cols_,
        .mi_rows = mi_rows_,
        .mi_cols = mi_cols_,
    };
}

MvRefBlock& ModeInfoGrid::motion(BlockModeInfo const& info) {
    return motion_[cell(info.mi_row, info.mi_col)];
}

void ModeInfoGrid::record_motion(MvRefBlock const& block) {
    size_t const origin = cell(block.mi_row, block.mi_col);
    motion_[origin] = block;
    int const row_end = std::min(block.mi_row + block_height_mi(block.size), mi_rows_);
    int const col_end = std::min(block.mi_col + block_width_mi(block.size), mi_cols_);
    MvRefUnit const unit{.block = static_cast<int32_t>(origin), .sub_mv = block.mv};
    for (int row = block.mi_row; row < row_end; ++row) {
        auto const first = motion_units_.begin() + static_cast<ptrdiff_t>(cell(row, block.mi_col));
        if (!block.is_warp) {
            std::fill_n(first, col_end - block.mi_col, unit);
            continue;
        }
        for (int col = block.mi_col; col < col_end; ++col) {
            auto& at = first[col - block.mi_col];
            at = unit;
            at.sub_mv[0] = warp_sub_mv(block.warp, (col / 2) * 8, (row / 2) * 8);
        }
    }
}

void ModeInfoGrid::forget_motion(BlockRect rect) {
    int const row_end = std::min(rect.mi_row + rect.height_mi(), mi_rows_);
    int const col_end = std::min(rect.mi_col + rect.width_mi(), mi_cols_);
    for (int row = rect.mi_row; row < row_end; ++row) {
        auto const first = motion_units_.begin() + static_cast<ptrdiff_t>(cell(row, rect.mi_col));
        std::fill_n(first, col_end - rect.mi_col, MvRefUnit{});
    }
}

std::vector<BlockModeInfo> ModeInfoGrid::blocks(PlaneGroup group) const {
    auto const g = static_cast<size_t>(group);
    std::vector<BlockModeInfo> out;
    for (size_t cell = 0; cell < owner_[g].size(); ++cell) {
        if (owner_[g][cell] == cell) {
            out.push_back(records_[g][cell]);
        }
    }
    return out;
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
